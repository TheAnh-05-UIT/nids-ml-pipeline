"""Train rotating catalog subsets through the unchanged User-TF exchange SDK.
Train theo batch, trao weights qua SL; xác nhận apply/checkpoint trước completion receipt.
"""
from contextlib import closing
import json
from pathlib import Path
import time

from .batch_data import CatalogTemplate, RoundReader, SUBSET_POLICY
from .client import send_receipt
from .contract import (context, encode_weights, fresh_output, read_artifact, require,
                       sha, unpack_message, validate_artifact, write_json)
from .job import http_request
from .readiness import CLIENT_INITIALIZATION_TIMEOUT, ready_witness
from nids_ml.alignment.full import Budget
from nids_ml.flows.mapped import readonly
from nids_ml.labeling.contracts import canonical_bytes
from nids_ml.training.batched import StreamTrainer, TrainingLimits, evaluate, save_checkpoint, restore_checkpoint
from nids_ml.evaluation.thresholds import validate_threshold


class RoundBudget(Budget):
    """Limit the time and resources available to a single local round."""
    deadline = None

    def check(self, *args, **kwargs):
        require(self.deadline is None or time.monotonic()<self.deadline, 'LOCAL_TRAINING_DEADLINE')
        return super().check(*args, **kwargs)


def phase_event(name,started,**fields):
    """Emit a structured phase event with elapsed monotonic time for the run log."""
    print(json.dumps(dict(event=name,wall_seconds=time.monotonic()-started,**fields)),flush=True)


class TrainingBatchWitness:
    """Record sample IDs supplied to the optimizer so the training pass can be checked against the planned subset."""
    def __init__(self,reader,expected_ids):
        self.reader=reader
        self.budget=reader.budget
        self.expected_ids=expected_ids
        self.observed_ids=[]

    def counts(self,split,client):
        return self.reader.counts(split,client)

    def batches(self,split,client,**kwargs):
        """Yield training batches while recording their exact sample membership."""
        with closing(self.reader.batches(split,client,**kwargs)) as batches:
            for batch in batches:
                ids=batch['sample_id']
                require(len(ids)==len(batch['y']) and len(self.observed_ids)+len(ids)<=len(self.expected_ids),
                        'TRAIN_OPTIMIZER_MEMBERSHIP')
                yield batch
                # train_epoch resumes this generator after the optimizer step succeeds.
                self.observed_ids.extend(ids)

    def verify(self):
        """Require the consumed sample IDs to match the selected subset."""
        require(sorted(self.observed_ids)==self.expected_ids,'TRAIN_OPTIMIZER_MEMBERSHIP')
        return self.observed_ids


class BatchTrainer:
    """Duck-typed SDK trainer: len(reader) is the true round contribution count.
    SDK nhận reader thay ndarray; không giả số mẫu hoặc load toàn pool vào RAM.
    """

    def __init__(self, template, output, *, verify_training_rows=False):
        self.spec,self.output=template,output
        self.trainer=StreamTrainer()
        self.reader=None
        self.transfer_context=None
        self.verify_training_rows=verify_training_rows

    @property
    def training_step(self):
        return self.trainer.steps

    def get_weights(self):
        return self.trainer.get_weights()

    def set_weights(self, arrays, training_step=0):
        """Validate incoming tensors and reset optimizer state for the next local update."""
        require(type(training_step) is int and training_step==0,'GLOBAL_OPTIMIZER_STEP_MUST_RESET')
        encode_weights(arrays,template=self.spec)
        start=time.monotonic()
        applying_global=self.training_step>0
        self.trainer.set_weights(arrays)
        if applying_global:
            phase_event('GLOBAL_APPLY',start)

    def train(self, x, y, epochs=1, batch_size=64):
        """Train against the active bounded round reader and save the local IUTFW artifact."""
        start=time.monotonic()
        require(x is self.reader and y is None and isinstance(x,RoundReader), 'BOUND_CATALOG_READER_REQUIRED')
        require(x.manifest['catalog_id']==self.spec.catalog_id and self.transfer_context is not None,
                'TRAIN_CATALOG_CONTEXT')
        require(type(epochs) is int and 1<=epochs<=3 and type(batch_size) is int
                and 1<=batch_size<=128,'TRAINING_BUDGET')
        updates=[]
        subset=x.report() if self.verify_training_rows else None

        for epoch in range(epochs):
            reader=TrainingBatchWitness(x,subset['sample_ids']) if self.verify_training_rows else x
            update=self.trainer.train_epoch(reader,x.client,batch_size=batch_size,
                epoch=(x.round_id-1)*epochs+epoch)
            if self.verify_training_rows:
                update['optimizer_sample_ids']=reader.verify()
            updates.append(update)

        raw=encode_weights(self.get_weights(),self.training_step,self.transfer_context,template=self.spec)
        with (self.output/f'round-{x.round_id}-local.iutfw').open('xb') as stream:
            stream.write(raw)
        phase_event('LOCAL_TRAINING',start,round_id=x.round_id,samples=len(x),steps=self.training_step)
        return dict(samples=len(x),epochs=epochs,steps=self.training_step,updates=updates,
                    subset=subset if self.verify_training_rows else x.report(),
                    optimizer='Adam reset on every global application')


def send_ready(cfg,peer,epoch,trainer,readers,target,started):
    """Report that the client verified its local inputs and applied the expected bootstrap for this epoch."""
    template=trainer.spec
    raw=read_artifact(cfg['initial_weights'],template=template)
    header,blobs,digest=validate_artifact(raw,template=template)
    require(header['training_step']==0 and sha(raw)==cfg['initial_sha256'],'READY_BOOTSTRAP')
    _,session=http_request('GET',cfg['peers'][peer],'/v1/ml/session',timeout=cfg['request_timeout'])
    require(session.get('protocol_version')==1 and session.get('job_id')==cfg['job_id']
            and session.get('sn_instance_id')==epoch and session.get('peer_id')==peer
            and session.get('participants')==sorted(cfg['peers'])
            and session.get('model_id')==cfg['model_id'] and session.get('round') is None,
            'READY_SL_SESSION')
    committed=session['committed']
    require(type(committed.get('version')) is int and committed['version']==0
            and committed.get('round_id') is None and committed.get('aggregator') is None
            and committed.get('weights_sha256')==cfg['initial_sha256'],'READY_SL_BOOTSTRAP')
    require(unpack_message(committed,None,template=template)==raw,'READY_SL_BOOTSTRAP_BYTES')
    np=trainer.trainer.np
    trainer.set_weights(tuple(np.frombuffer(x,dtype='<f4').reshape(shape).copy()
                              for x,(_,shape) in zip(blobs,template.tensors)),0)
    require(sha(b''.join(x.tobytes() for x in trainer.get_weights()))==digest,'READY_MODEL_INITIAL_TENSOR')

    for reader in readers:
        where,args=reader.selection('train',reader.client)
        with readonly(reader.index) as db:
            rows=db.execute('SELECT id,sha,group_id,y,family FROM samples WHERE '+where+' ORDER BY id',args).fetchall()
        require(len(rows)==cfg['samples'][peer] and sha(canonical_bytes(rows))==cfg['pilot']['memberships'][peer],
                'READY_EXACT_ROUND_MEMBERSHIP')

    witness=ready_witness(cfg,peer,epoch,digest)
    status,response=http_request('POST',cfg['controller_url'],'/v1/controller/receipts',witness,cfg['request_timeout'])
    require(status==200 and response=={'protocol_version':1,'ready_accepted':True},'CLIENT_READY_REJECTED')
    write_json(target/'client-ready.json',witness)
    phase_event('CLIENT_INITIALIZATION',started,peer=peer)


def finish_round(cfg, peer, epoch, rid, trainer, reader, index, target, result, threshold):
    """Record the applied global payload and send the controller the client's completion evidence."""
    require(result['round_id']==rid and result['global_version']==rid
            and ('pilot' not in cfg or result.get('peer_id')==peer),
            'ROUND_RECEIPT_IDENTITY')
    start=time.monotonic()
    checkpoint_dir=target/f'round-{rid}-checkpoint'
    checkpoint_dir.mkdir()
    saved=save_checkpoint(trainer.trainer,checkpoint_dir,cfg['catalog_id'])
    probe,restored=restore_checkpoint(checkpoint_dir,expected_catalog_id=cfg['catalog_id'])
    require(saved['weights_sha256']==restored['weights_sha256']==result['global_tensor_sha256'],
            'CHECKPOINT_GLOBAL_TENSOR')

    with closing(reader.batches('validation',index,batch_size=cfg['batch_size'])) as probe_batches:
        batch=next(probe_batches,None)
        require(batch is not None and len(batch['y'])>0,'CHECKPOINT_RESTORE')
        probabilities=trainer.trainer.predict(batch['X']).reshape(-1)
        restored_probabilities=probe.predict(batch['X']).reshape(-1)
        error=float(trainer.trainer.np.max(trainer.trainer.np.abs(probabilities-restored_probabilities)))

    require(error<=1e-7,'CHECKPOINT_RESTORE')
    phase_event('CHECKPOINT_PARITY',start,peer=peer,round_id=rid)
    record=dict(result,checkpoint_restore_max_error=error)
    if 'pilot' in cfg:
        # Save a bounded witness for the native evaluator's cross-runtime parity check.
        record['checkpoint_probe']=dict(sample_ids=list(map(int,batch['sample_id'])),
                                        probabilities=restored_probabilities.tolist())
    else:
        start=time.monotonic()
        record['validation']=evaluate(trainer.trainer,reader,'validation',index,
                                      batch_size=cfg['batch_size'],threshold=threshold)
        phase_event('FULL_VALIDATION',start,peer=peer,round_id=rid)
    write_json(target/f'round-{rid}.json',record)
    receipt={k:result[k] for k in ('round_id','base_version','base_sha256','global_version','global_sha256',
             'base_tensor_sha256','training_start_tensor_sha256','global_tensor_sha256','samples')}
    receipt.update(protocol_version=1,run_id=cfg['run_id'],job_id=cfg['job_id'],sn_instance_id=epoch,
                   peer_id=peer,model_id=trainer.spec.identity)
    start=time.monotonic()
    send_receipt(cfg,receipt)
    phase_event('RECEIPT_COMPLETION',start,peer=peer,round_id=rid)
    return record


def run_batch_client(cfg, peer, catalog, output, *, workspace, sources=None,skip_test=False,threshold=.5,
                     verified_catalog=None,initialization_started=None):
    """Select local subsets, run the SDK exchange, and verify the results for each configured pilot round."""
    from user_tf.exchange import MLExchangeClient, ModelExchangeError
    from nids_ml.models.flow_cnn import runtime_info

    require(peer in cfg['peers'],'PEER_IDENTITY')
    if initialization_started is None:
        initialization_started=time.monotonic()
    require(type(skip_test) is bool,'SKIP_TEST_MUST_BE_BOOL')
    threshold=validate_threshold(threshold)
    index=sorted(cfg['peers']).index(peer)
    # Validate both round memberships and all local inputs before network/training.
    # Kiểm catalog, subset và đủ data trước khi đăng ký completion hoặc upload.
    if 'pilot' in cfg:
        require(skip_test and threshold==.5,'PILOT_VALIDATION_ONLY_THRESHOLD')
        require(verified_catalog is not None
                and verified_catalog.directory==Path(catalog).absolute()
                and verified_catalog.workspace==Path(workspace).resolve()
                and verified_catalog.overrides==dict(sources or {})
                and verified_catalog.manifest['catalog_id']==cfg['catalog_id'], 'PILOT_VERIFIED_CATALOG_CONTEXT')
        readers=[RoundReader.from_verified(verified_catalog,index,rid,cfg['subset_cap']) for rid in (1,2)]
    else:
        readers=[RoundReader(catalog,workspace,index,rid,cfg['subset_cap'],sources=sources) for rid in (1,2)]
    for reader in readers:
        require(reader.manifest['catalog_id']==cfg['catalog_id'] and reader.pool==cfg['pool_samples'][peer]
                and len(reader)==cfg['samples'][peer], 'CATALOG_JOB_SAMPLE_MISMATCH')
        for split in (('train','validation') if skip_test else ('train','validation','test')):
            reader.preflight(split,index)

    target=fresh_output(output)
    target.mkdir()
    budget=RoundBudget(target,TrainingLimits())
    records=[]
    used=set()

    try:
        trainer=BatchTrainer(CatalogTemplate(cfg['catalog_id']),target,verify_training_rows='pilot' in cfg)
        deadline=time.monotonic()+cfg['startup_timeout']
        while True:
            try:
                _,health=http_request('GET',cfg['sn_url'],'/health',timeout=cfg['request_timeout'])
                require(health.get('service')=='independent-sn' and health.get('api_version')=='1','SN_HEALTH')
                epoch=health['instance_id']
                break
            except OSError:
                require(time.monotonic()<deadline,'STARTUP_TIMEOUT')
                time.sleep(cfg['poll_interval'])

        class PacedClient(MLExchangeClient):
            """Space session polling requests and record timings for update submission, global fetch, and the applied-model acknowledgment."""
            next_session=0.

            def session(self,*args):
                time.sleep(max(0.,self.next_session-time.monotonic()))
                self.next_session=time.monotonic()+cfg['poll_interval']
                return super().session(*args)

            def request(self,method,path,*args,**kwargs):
                start=time.monotonic()
                result=super().request(method,path,*args,**kwargs)
                if path=='/v1/ml/updates':
                    phase_event('UPDATE_SUBMISSION',start,peer=peer)
                elif path.startswith('/v1/ml/global/'):
                    phase_event('GLOBAL_FETCH',start,peer=peer,path=path)
                elif path=='/v1/ml/applied':
                    phase_event('GLOBAL_APPLY_ACK',start,peer=peer)
                return result

        client=PacedClient(cfg['peers'][peer],peer,sorted(cfg['peers']),cfg['job_id'],epoch,
                           request_timeout=cfg['request_timeout'])
        if 'pilot' in cfg:
            send_ready(cfg,peer,epoch,trainer,readers,target,initialization_started)
        for rid,reader in enumerate(readers,1):
            wait=CLIENT_INITIALIZATION_TIMEOUT if rid==1 and 'pilot' in cfg else cfg['round_timeout']
            deadline=time.monotonic()+wait
            while True:
                require(time.monotonic()<deadline,'ROUND_WAIT_TIMEOUT')
                _,health=http_request('GET',cfg['sn_url'],'/health',timeout=cfg['request_timeout'])
                require(health.get('instance_id')==epoch,'SN_EPOCH_CHANGED')
                try:
                    session=client.session(trainer.spec,rid)
                    require(session['round']['phase']=='collecting','ROUND_NOT_COLLECTING')
                    break
                except ModelExchangeError as error:
                    if not any(code in str(error) for code in ('Stale round','SN_UNAVAILABLE')):
                        raise
                time.sleep(cfg['poll_interval'])
            reader.scratch=target
            reader.budget=budget
            budget.deadline=time.monotonic()+cfg['round_timeout']
            trainer.reader=reader
            trainer.transfer_context=context(epoch,rid,peer,'local')
            result=client.train_round(trainer,reader,None,rid,epochs=cfg['epochs'],batch_size=cfg['batch_size'],
                                      timeout=cfg['round_timeout'],checkpoint_dir=None)
            raw=encode_weights(trainer.get_weights(),0,context(epoch,rid,result['aggregator'],'global'),template=trainer.spec)
            require(sha(raw)==result['global_sha256'],'GLOBAL_ARTIFACT_RECONSTRUCTION')
            with (target/f'round-{rid}-global.iutfw').open('xb') as stream:
                stream.write(raw)
            message=client.request('GET',f'/v1/ml/global/{rid}')
            require(message['weights_sha256']==sha(raw) and set(message['contributions'])==set(cfg['peers']) and all(
                message['contributions'][p]['samples']==cfg['samples'][p] for p in cfg['peers']), 'GLOBAL_CONTRIBUTION_COUNTS')
            write_json(target/f'round-{rid}-global-message.json',message)
            records.append(finish_round(cfg,peer,epoch,rid,trainer,reader,index,target,result,threshold))
            used.update(result['training']['subset']['sample_ids'])
            print(json.dumps(dict(event='NIDS_BATCH_ROUND_COMPLETED',peer=peer,round_id=rid,
                samples=result['samples'],global_sha256=sha(raw))),flush=True)
        budget.deadline=None
        test=dict(status='SKIPPED_BY_REQUEST',samples=0)
        if not skip_test:
            with (target/'test-predictions.csv').open('x',encoding='utf-8',newline='') as stream:
                test=evaluate(trainer.trainer,readers[-1],'test',index,batch_size=cfg['batch_size'],predictions=stream,threshold=threshold)
        report=dict(status='PASS_NIDS_BATCH_SWARM_CLIENT',peer_id=peer,client=index,job_id=cfg['job_id'],
            run_id=cfg['run_id'],catalog_id=cfg['catalog_id'],model_id=trainer.spec.identity,
            pool_samples=readers[0].pool,per_round_samples=cfg['samples'][peer],unique_training_samples=len(used),
            full_pool_seen_across_rounds=len(used)==readers[0].pool,subset_policy=SUBSET_POLICY,
            runtime=runtime_info(),rounds=records,test=test,label_provenance='DATASET_PROVIDED_MAPPED',
            evaluation_threshold=threshold,test_evaluated=not skip_test,
            independent_ground_truth_verified=False,native_ARM64='REQUIRES_HOST_EVIDENCE',
            resources=dict(peak_python_rss_bytes=budget.peak_python_rss,peak_scratch_bytes=budget.peak_scratch))
        if 'pilot' in cfg:
            report['final_validation_status']='FINAL_VALIDATION_PENDING'
        write_json(target/'result.json',report)
        return report
    except Exception as error:
        write_json(target/'FAILED.json',dict(error=str(error),completed_rounds=len(records),automatic_retry=False))
        raise
