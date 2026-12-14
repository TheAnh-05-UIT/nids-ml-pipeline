"""CLI for catalog-bound, two-round batch Swarm jobs; network roles default to dry-run.
Tạo job riêng và chạy từng role có duyệt; không Docker/SSH, không thay job pilot cũ.
"""
import argparse
import json
import math
from pathlib import Path
import re
import signal
import threading
import time
from uuid import uuid4

from .batch_data import CatalogTemplate, SUBSET_POLICY
from nids_ml.flows.mapped import readonly
from .contract import PARTICIPANTS, encode_weights, fresh_output, read_artifact, require, root_url, sha, validate_artifact, write_json
from .job import launch_sl, run_controller
from nids_ml.labeling.contracts import canonical_bytes, strict_json
from nids_ml.pcap.decoder import file_sha256, regular_file
from nids_ml.storage.partitioned import PartitionReader
from nids_ml.storage import cloud_pilot

FORMAT='nids-batch-swarm-job/1.0.0'
KEYS={'format','run_id','job_id','catalog_id','model_id','sn_url','peers','controller_url',
      'initial_weights','initial_sha256','pool_samples','samples','subset_policy','subset_cap',
      'round_ids','epochs','batch_size','request_timeout','poll_interval','round_timeout','startup_timeout'}


PILOT_INITIAL_TENSOR_SHA256='cba12f87238a316754bb1d5f5b68d27957f2811b609855b9d7e8eed991360ef9'
_PILOT_MODE_COUNTS={
    'iid': ((125,125,125),(125,125,125)),
    'non-iid': ((125,200,50),(125,50,200)),
}
_PILOT_FAMILIES=('Normal','DDoS_HTTP','DDoS_TCP')


def _digest(value):
    return isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value) is not None


def validate_pilot_binding(cfg,tensor_sha256):
    """Check that the job metadata is bound to the same bootstrap tensor digest and pilot memberships."""
    pilot=cfg['pilot']
    require(isinstance(pilot,dict) and set(pilot)=={'mode','pair_id','manifest_sha256','memberships','corpus'}
            and pilot['mode'] in _PILOT_MODE_COUNTS and isinstance(pilot['pair_id'],str)
            and pilot['pair_id'].startswith('sha256:') and _digest(pilot['pair_id'][7:])
            and _digest(pilot['manifest_sha256']),'PILOT_CATALOG_BINDING')
    require(tensor_sha256==PILOT_INITIAL_TENSOR_SHA256,'PILOT_INITIAL_TENSOR')
    require(isinstance(pilot['memberships'],dict) and set(pilot['memberships'])==set(PARTICIPANTS)
            and all(_digest(v) for v in pilot['memberships'].values()),'PILOT_MEMBERSHIP_SEAL')
    require(isinstance(pilot['corpus'],dict) and set(pilot['corpus'])=={'all','train','validation','test'}
            and all(_digest(v) for v in pilot['corpus'].values()),'PILOT_CORPUS_SEAL')
    require(cfg['initial_weights']=='initial.iutfw' and cfg['subset_cap']==4096 and cfg['round_ids']==[1,2]
            and cfg['epochs']==1 and cfg['batch_size']==64
            and cfg['pool_samples']==cfg['samples']==dict.fromkeys(PARTICIPANTS,375),'PILOT_TRAINING_CONTRACT')
    urls=[root_url(v) for v in (cfg['sn_url'],cfg['controller_url'],*cfg['peers'].values())]
    canonical={(u.scheme,u.hostname.rstrip('.'),u.port or (443 if u.scheme=='https' else 80)) for u in urls}
    require(len(canonical)==4,'PILOT_CANONICAL_ENDPOINT_ALIAS')


def pilot_catalog_binding(reader):
    """Build the dataset and membership binding from a verified partition reader."""
    m=reader.manifest
    require(m['format'] in ('nids-ddos-connection-catalog/1.0.0',cloud_pilot.MEMBER) and m['mode'] in _PILOT_MODE_COUNTS
            and m['seed']==42 and all(s['owner'] is None for s in m['sources']),'PILOT_SHARED_MEMBER')
    memberships={}
    with readonly(reader.index) as db:
        for client,peer in enumerate(PARTICIPANTS):
            entries=db.execute("SELECT id,sha,group_id,y,family FROM samples WHERE eligible=1 "
                "AND split='train' AND client=? ORDER BY id",(client,)).fetchall()
            counts={family:sum(row[4]==family for row in entries) for family in _PILOT_FAMILIES}
            expected=dict(zip(_PILOT_FAMILIES,_PILOT_MODE_COUNTS[m['mode']][client]))
            require(len(entries)==375 and counts==expected and sum(row[3]==0 for row in entries)==125,
                    'PILOT_MEMBERSHIP_COUNTS')
            memberships[peer]=sha(canonical_bytes(entries))

    return dict(mode=m['mode'],pair_id=m['pair_id'],manifest_sha256=file_sha256(reader.directory/'manifest.json'),
                memberships=memberships,corpus=m['audit']['corpus'])


def validate_pilot_client(cfg,catalog,workspace,sources):
    """Verify that local catalog data matches the admitted job and peer before training."""
    reader=PartitionReader(catalog,workspace,sources=sources)
    require(reader.manifest['catalog_id']==cfg['catalog_id'] and pilot_catalog_binding(reader)==cfg['pilot'],
            'PILOT_MEMBERSHIP_MISMATCH')
    for client in (0,1):
        for split in ('train','validation'):
            reader.preflight(split,client)

    return reader


def load_batch_job(path):
    """Validate a batch job descriptor before any network or training operation."""
    path=regular_file(path)
    require(path.stat().st_size<=16384,'JOB_CONFIG_SIZE')
    cfg=strict_json(path.read_bytes())
    require(isinstance(cfg,dict) and set(cfg) in (KEYS,KEYS|{'pilot'}) and cfg['format']==FORMAT,'BATCH_JOB_SCHEMA')
    require(isinstance(cfg['run_id'],str) and re.fullmatch('[a-f0-9]{32}',cfg['run_id'])
            and cfg['job_id']=='nids-batch-'+cfg['run_id'],'FRESH_BATCH_JOB_ID')
    template=CatalogTemplate(cfg['catalog_id'])
    require(cfg['model_id']==template.identity,'CATALOG_BOUND_MODEL_ID')
    require(isinstance(cfg['peers'],dict) and set(cfg['peers'])==set(PARTICIPANTS),'TWO_PEERS_REQUIRED')
    urls=[cfg['sn_url'],cfg['controller_url'],*cfg['peers'].values()]

    for url in urls:
        root_url(url)
    require(len(set(urls))==4,'ENDPOINT_CONFLICT')
    require(type(cfg['subset_cap']) is int and 2<=cfg['subset_cap']<=4096
            and cfg['subset_policy']==SUBSET_POLICY,'SUBSET_POLICY')

    for key in ('pool_samples','samples'):
        require(isinstance(cfg[key],dict) and set(cfg[key])==set(PARTICIPANTS)
                and all(type(v) is int and 2<=v<=3500000 for v in cfg[key].values()),'SAMPLE_COUNTS')
    require(all(cfg['samples'][p]==min(cfg['subset_cap'],cfg['pool_samples'][p]) for p in PARTICIPANTS),
            'TRUE_PER_ROUND_SAMPLE_COUNTS')
    require(type(cfg['round_ids']) is list and len(cfg['round_ids'])==2
            and all(type(v) is int for v in cfg['round_ids']) and cfg['round_ids']==[1,2],'TWO_FRESH_ROUNDS_REQUIRED')
    require(type(cfg['epochs']) is int and 1<=cfg['epochs']<=3 and type(cfg['batch_size']) is int
            and 1<=cfg['batch_size']<=128,'TRAINING_BUDGET')

    for key,low,high in [('request_timeout',.05,5),('poll_interval',.05,1),
                         ('round_timeout',5,600),('startup_timeout',5,600)]:
        require(type(cfg[key]) in (float,int) and math.isfinite(cfg[key]) and low<=cfg[key]<=high,'JOB_TIMING:'+key)
    require(isinstance(cfg['initial_sha256'],str) and re.fullmatch('[a-f0-9]{64}',cfg['initial_sha256']), 'JOB_HASH')
    require(isinstance(cfg['initial_weights'],str),'BOOTSTRAP_PATH')
    initial=Path(cfg['initial_weights'])
    if not initial.is_absolute():
        initial=path.parent/initial
    raw=read_artifact(initial,template=template)
    header,_,tensor=validate_artifact(raw,template=template)
    require(sha(raw)==cfg['initial_sha256'] and header['training_step']==0,'BOOTSTRAP_HASH_OR_STEP')
    if 'pilot' in cfg:
        validate_pilot_binding(cfg,tensor)
    return dict(cfg,initial_weights=str(initial.absolute()))


def bootstrap(catalog,workspace,output,urls,*,cap=4096,epochs=1,batch_size=64,round_timeout=600.):
    """Create the batch job and its initial CNN weights in a new output directory."""
    from nids_ml.training.batched import StreamTrainer
    require(type(cap) is int and 2<=cap<=4096 and type(epochs) is int and 1<=epochs<=3
            and type(batch_size) is int and 1<=batch_size<=128,'BOOTSTRAP_TRAINING_BUDGET')
    require(type(round_timeout) in (float,int) and math.isfinite(round_timeout)
            and 5<=round_timeout<=600,'ROUND_TIMEOUT')
    require(isinstance(urls,dict) and set(urls)=={'sn','sl-a','sl-b','controller'},'BOOTSTRAP_ENDPOINTS')

    for url in urls.values():
        root_url(url)
    require(len(set(urls.values()))==4,'ENDPOINT_CONFLICT')
    reader=PartitionReader(catalog,workspace)
    target=fresh_output(output)
    template=CatalogTemplate(reader.manifest['catalog_id'])
    pool={p:sum(reader.counts('train',i).values()) for i,p in enumerate(PARTICIPANTS)}
    cfg=dict(format=FORMAT,run_id=uuid4().hex,catalog_id=template.catalog_id,model_id=template.identity,
        sn_url=urls['sn'],peers={p:urls[p] for p in PARTICIPANTS},controller_url=urls['controller'],
        initial_weights='initial.iutfw',pool_samples=pool,samples={p:min(cap,n) for p,n in pool.items()},
        subset_policy=SUBSET_POLICY,subset_cap=cap,round_ids=[1,2],epochs=epochs,batch_size=batch_size,
        request_timeout=1.,poll_interval=.25,round_timeout=round_timeout,startup_timeout=120.)
    cfg['job_id']='nids-batch-'+cfg['run_id']
    # Fresh output is retained on failure; never overwrite/replay an earlier bootstrap.
    # Khi lỗi giữ output để review, không ghi đè hoặc tự retry bootstrap.
    target.mkdir()
    raw=encode_weights(StreamTrainer().get_weights(),template=template)

    with (target/'initial.iutfw').open('xb') as stream:
        stream.write(raw)
    cfg['initial_sha256']=sha(raw)
    write_json(target/'job.json',cfg)
    load_batch_job(target/'job.json')
    result=dict(status='BOOTSTRAPPED',config=str(target/'job.json'),catalog_id=template.catalog_id,
        model_id=template.identity,job_id=cfg['job_id'],initial_sha256=sha(raw),
        pool_samples=pool,per_round_samples=cfg['samples'],subset_policy=SUBSET_POLICY)
    write_json(target/'manifest.json',result)
    return result


def main(argv=None):
    """Dispatch batch bootstrap, role startup, or verification through the public CLI."""
    parser=argparse.ArgumentParser(description='Catalog-bound NIDS batch Swarm; two rotating subsets, max 4096/client/round. Network requires --execute-approved.')
    commands=parser.add_subparsers(dest='command',required=True)
    setup=commands.add_parser('bootstrap')
    for key in ('catalog','output','sn-url','sl-a-url','sl-b-url','controller-url'):
        setup.add_argument('--'+key,required=True)

    setup.add_argument('--workspace',default=str(Path(__file__).resolve().parents[4]))
    setup.add_argument('--subset-cap',type=int,default=4096)
    setup.add_argument('--epochs',type=int,default=1)
    setup.add_argument('--batch-size',type=int,default=64)
    setup.add_argument('--round-timeout',type=float,default=600.)
    commands.add_parser('validate').add_argument('--config',required=True)
    verify=commands.add_parser('verify')
    verify.add_argument('--config',required=True)

    for key in ('controller','client-a','client-b'):
        verify.add_argument('--'+key,required=True)
    for role in ('sl','client','controller'):
        sub=commands.add_parser(role)
        sub.add_argument('--config',required=True)
        sub.add_argument('--execute-approved',action='store_true')
        if role in ('sl','client'):
            sub.add_argument('--peer-id',choices=PARTICIPANTS,required=True)
        if role in ('sl','controller'):
            sub.add_argument('--bind',default='127.0.0.1')
            sub.add_argument('--port',type=int,required=True)
        if role in ('client','controller'):
            sub.add_argument('--output',required=True)
        if role=='client':
            sub.add_argument('--catalog',required=True)
            sub.add_argument('--source',action='append',default=[],help='DATASET_SHA256=LOCAL_SHARDS_DIRECTORY')
            sub.add_argument('--workspace',default=str(Path(__file__).resolve().parents[4]))
            sub.add_argument('--skip-test',action='store_true')
            sub.add_argument('--threshold',type=float,default=.5,help='Evaluation threshold only; never changes exchanged weights')

    args=parser.parse_args(argv)
    try:
        if args.command=='bootstrap':
            require(type(args.subset_cap) is int and 2<=args.subset_cap<=4096,'SUBSET_CAP')
            report=bootstrap(args.catalog,args.workspace,args.output,
                dict(sn=args.sn_url,**{'sl-a':args.sl_a_url,'sl-b':args.sl_b_url,'controller':args.controller_url}),
                cap=args.subset_cap,epochs=args.epochs,batch_size=args.batch_size,round_timeout=args.round_timeout)
        else:
            cfg=load_batch_job(args.config)
            template=CatalogTemplate(cfg['catalog_id'])
            report=dict(status='VALID' if args.command=='validate' else 'DRY_RUN',job_id=cfg['job_id'],
                model_id=template.identity,catalog_id=cfg['catalog_id'],pool_samples=cfg['pool_samples'],
                per_round_samples=cfg['samples'],subset_policy=SUBSET_POLICY,network_actions=[])
            if args.command=='client':
                initialization_started=time.monotonic()
                from nids_ml.evaluation.thresholds import validate_threshold
                report.update(evaluation_threshold=validate_threshold(args.threshold),test_evaluation_planned=not args.skip_test)
                sources={}
                if 'pilot' in cfg or args.execute_approved:
                    for entry in args.source:
                        key,sep,value=entry.partition('=')
                        require(sep and key and value and key not in sources,'SOURCE_OVERRIDE')
                        sources[key]=value
                if 'pilot' in cfg:
                    require(args.skip_test and args.threshold==.5,'PILOT_VALIDATION_ONLY_THRESHOLD')
                    verified_catalog=validate_pilot_client(cfg,args.catalog,args.workspace,sources)
                    report.update(pilot_membership_verified=True,client=args.peer_id)
            if args.command=='verify':
                from .verify import verify_exchange,read_json
                control=read_json(Path(args.controller)/'result.json')
                require(control['job_id']==cfg['job_id'] and control['run_id']==cfg['run_id']
                        and control['per_round_samples']==cfg['samples'],'VERIFY_JOB_IDENTITY')
                report=verify_exchange(args.controller,args.client_a,args.client_b,template=template,batch=True)
            elif args.command!='validate' and args.execute_approved:
                if args.command=='client':
                    from .batch_client import run_batch_client
                    report=run_batch_client(cfg,args.peer_id,args.catalog,args.output,workspace=args.workspace,sources=sources,
                        skip_test=args.skip_test,threshold=args.threshold,
                        verified_catalog=verified_catalog if 'pilot' in cfg else None,
                        initialization_started=initialization_started)
                else:
                    require(type(args.port) is int and 1<=args.port<=65535,'LISTEN_PORT')
                    if args.command=='controller':
                        report=run_controller(cfg,args.output,args.bind,args.port,template=template)
                    else:
                        stop=threading.Event()
                        for sig in (signal.SIGTERM,signal.SIGINT):
                            signal.signal(sig,lambda *_:stop.set())
                        launch_sl(cfg,args.peer_id,args.bind,args.port,stop,template=template)
                        report=dict(status='STOPPED')
        print(json.dumps(report,indent=2,allow_nan=False))
        return 0
    except (ValueError,KeyError,TypeError,OSError,RuntimeError,ImportError) as error:
        print(json.dumps(dict(status='FAIL',error=str(error),automatic_retry=False)))
        return 2


if __name__=='__main__':
    raise SystemExit(main())
