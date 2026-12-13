"""Small synthetic mixed-provenance plans; never dataset or board training results."""
from collections import Counter
from contextlib import closing,redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import test_partitioned_training as mapped
import test_temporal_catalog as temporal
from nids_ml.labeling.contracts import canonical_bytes
from nids_ml.adapters.swarm.contract import encode_weights,sha
from nids_ml.adapters.swarm.full_job import FORMAT as JOB_FORMAT,FullTemplate,main,samples_for
from nids_ml.adapters.swarm.full_runtime import run_client
from nids_ml.storage.planned import PlanBank
from nids_ml.training.full_plan import FORMAT as PLAN_FORMAT,POLICY,compile_plan,identity,schedule,span,REF


class FullPlanTests(unittest.TestCase):
    def setUp(self):
        import h5py
        self.edge=mapped.PartitionTests();self.edge.setUp();self.addCleanup(self.edge.tearDown)
        self.work=self.edge.work
        dataset=self.edge.dataset('edge',shift=50000)
        path=dataset/'flows-00000.h5'
        with h5py.File(path,'r+') as h:
            for i in range(len(h['y'])):
                if h['y'][i]:
                    family='DDoS_TCP' if i%2 else 'DDoS_ICMP'
                    meta=json.loads(h['metadata'][i].tobytes());meta['attack_type']=family;meta['attack_types']=[family]
                    h['metadata'][i]=canonical_bytes(meta);h['attack_type'][i]=family.encode()
            counts=Counter(v.decode() for v in h['attack_type'][:])
        self.edge.fx.refresh_shard(dataset)
        m=json.loads((dataset/'manifest.json').read_bytes());m['attack_type_counts']=dict(counts)
        (dataset/'manifest.json').write_bytes(canonical_bytes(m))
        self.edge_path,self.edge_manifest=self.edge.catalog([(dataset,None)],'edge-catalog')
        self.mqtt=temporal.TemporalTests();self.mqtt.setUp();self.addCleanup(self.mqtt.doCleanups)
        self.mqtt.work=self.work;self.mqtt.fixture.work=self.work
        self.mqtt.sources();self.mqtt_manifest=self.mqtt.build('mqtt-catalog')
        self.mqtt_path=self.work/'artifacts/runs/mqtt-catalog'
        self.output=self.work/'artifacts/runs/full-plan'

    def compile(self,**kwargs):
        return compile_plan(self.edge_path,self.mqtt_path,self.work,self.output,
            policy_path=self.mqtt.policy_path,policy_sha=self.mqtt.policy_sha,cap=8,**kwargs)

    def bank(self,client):
        return PlanBank(self.output,self.work,client,policy_path=self.mqtt.policy_path,policy_sha=self.mqtt.policy_sha)

    def test_small_plan_preserves_splits_and_covers_every_sample_exactly_once(self):
        m=self.compile();self.assertFalse((self.output/'selection.sqlite').exists())
        self.assertEqual(m['missing_requested_families'],['DDoS_HTTP','DDoS_UDP'])
        self.assertEqual(m['statistics']['excluded_cross_parent_duplicate_rows'],0)
        expected={s:sum(self.edge_manifest['split_counts'][s].values())+sum(self.mqtt_manifest['split_counts'][s].values())
                  for s in ('train','validation','test')}
        self.assertEqual({s:sum(v.values()) for s,v in m['split_counts'].items()},expected)
        sets=[];evaluation=Counter()
        for client in (0,1):
            bank=self.bank(client);seen=[]
            for rid in range(1,m['total_rounds']+1):
                with closing(bank.reader('train',round_id=rid,scratch=self.output)) as reader:
                    self.assertTrue(2<=len(reader)<=8)
                    for batch in reader.batches('train',client,batch_size=3,epoch=0):seen.extend(batch['sample_id'])
            self.assertEqual(len(seen),len(set(seen)))
            self.assertEqual(len(seen),sum(bank.entry['train_counts'].values()));sets.append(set(seen))
            for split in ('validation','test'):
                with closing(bank.reader(split)) as reader:
                    evaluation[split]+=sum(len(b['X']) for b in reader.batches(split,client,batch_size=4))
        self.assertFalse(sets[0]&sets[1])
        self.assertEqual(dict(evaluation),{s:expected[s] for s in ('validation','test')})
        self.assertLess(sum(p.stat().st_size for p in self.output.glob('*.refs')),10000)

    def test_multiple_passes_reuse_complete_references_with_explicit_pass_count(self):
        m=self.compile(passes=3);self.assertEqual(m['total_rounds'],3*m['rounds_per_pass'])
        bank=self.bank(0)
        with closing(bank.reader('train',round_id=1)) as a,closing(bank.reader('train',round_id=1+m['rounds_per_pass'])) as b:
            self.assertEqual(a.report()['reference_sha256'],b.report()['reference_sha256'])

    def test_full_plan_rejects_pair_member_after_reader_dispatch(self):
        from nids_ml.data.catalog import MEMBER_FORMAT
        from types import SimpleNamespace
        with patch('nids_ml.training.full_plan.PartitionReader',
                   return_value=SimpleNamespace(manifest={'format':MEMBER_FORMAT})):
            with self.assertRaisesRegex(ValueError,'FULL_PLAN_MAPPED_V1_PARENT_REQUIRED'):
                self.compile()
        self.assertFalse(self.output.exists())

    def test_reference_tamper_and_wrong_policy_fail_closed(self):
        m=self.compile();p=self.output/m['clients']['0']['filename']
        with p.open('ab') as f:f.write(b'x')
        with self.assertRaisesRegex(ValueError,'FULL_REFERENCE_SHA'):self.bank(0)
        with self.assertRaises(ValueError):
            PlanBank(self.output,self.work,1,policy_path=self.mqtt.policy_path,policy_sha='0'*64)

    def test_no_overwrite_and_source_preflight_hashes_real_hdf5(self):
        m=self.compile()
        with self.assertRaises(ValueError):self.compile()
        bank=self.bank(0);bank.preflight()
        reader=next(iter(bank.readers.values()));path=reader.identities[0][0]
        with path.open('ab') as f:f.write(b'fixture tamper')
        with self.assertRaises(ValueError):
            with closing(bank.reader('train',round_id=1)) as r:list(r.batches('train',0))

    def test_all_cross_parent_duplicate_rows_are_excluded(self):
        import sqlite3
        from nids_ml.data.temporal_catalog import identity
        from nids_ml.pcap.decoder import file_sha256
        with closing(sqlite3.connect(self.edge_path/'catalog.sqlite')) as db:
            digest=db.execute("SELECT sha FROM samples WHERE eligible=1 AND split='train' AND y=0 LIMIT 1").fetchone()[0]
        with closing(sqlite3.connect(self.mqtt_path/'catalog.sqlite')) as db:
            sid=db.execute("SELECT id FROM samples WHERE eligible=1 AND split='train' AND y=0 LIMIT 1").fetchone()[0]
            db.execute('UPDATE samples SET sha=? WHERE id=?',(digest,sid));db.commit()
        # Only this synthetic catalog is modified to exercise the cross-parent collision guard.
        p=self.mqtt_path/'manifest.json';m=json.loads(p.read_bytes())
        m['index']['sha256']=file_sha256(self.mqtt_path/'catalog.sqlite');m['catalog_id']=identity(m)
        p.write_bytes(canonical_bytes(m))
        plan=self.compile()
        self.assertEqual(plan['statistics']['excluded_cross_parent_duplicate_rows'],2)
        self.assertEqual(plan['statistics']['retained_samples'],plan['statistics']['input_selected_rows']-2)


class ScheduleTests(unittest.TestCase):
    def test_cli_rejects_plan_with_same_total_rounds_but_different_schedule(self):
        import numpy as np

        counts={str(client):{'0':4,'1':4} for client in (0,1)}
        plan=dict(format=PLAN_FORMAT,policy=POLICY,training_ready=True,training=False,
                  clients={k:{'train_counts':v} for k,v in counts.items()},
                  subset_cap=4,passes=1,rounds_per_pass=2,total_rounds=2)
        plan['plan_id']=identity(plan)
        spec=FullTemplate(plan['plan_id'])
        raw=encode_weights([np.zeros(shape,dtype='<f4') for _,shape in spec.tensors],template=spec)
        cfg=dict(format=JOB_FORMAT,run_id='a'*32,job_id='nids-full-'+'a'*32,
                 plan_id=spec.plan_id,model_id=spec.identity,initial_weights='initial.iutfw',initial_sha256=sha(raw),
                 sn_url='http://127.0.0.1:8000',peers={'sl-a':'http://127.0.0.1:9001','sl-b':'http://127.0.0.1:9002'},
                 controller_url='http://127.0.0.1:9600',pool_counts=counts,subset_cap=4,passes=1,
                 rounds_per_pass=2,total_rounds=2,batch_size=4,seed=42,request_timeout=1.,poll_interval=.25,
                 round_timeout=15.,startup_timeout=15.,missing_families_accepted=False)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'initial.iutfw').write_bytes(raw)
            (path/'manifest.json').write_bytes(canonical_bytes(plan))
            job=path/'job.json'
            for current,status in ((cfg,0),(dict(cfg,subset_cap=8,passes=2,rounds_per_pass=1),2)):
                job.write_bytes(canonical_bytes(current))
                output=io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(main(['validate','--config',str(job),'--plan',str(path)]),status)
                if status:
                    self.assertEqual(json.loads(output.getvalue())['error'],'FULL_PLAN_JOB_BINDING')
                    with patch('nids_ml.adapters.swarm.full_runtime.PlanBank') as bank:
                        bank.return_value.manifest=plan
                        with self.assertRaisesRegex(ValueError,'FULL_PLAN_JOB_BINDING'):
                            run_client(current,'sl-a',path,path/'output',workspace=path,
                                       policy_path=None,policy_sha=None)
                        bank.return_value.preflight.assert_not_called()
                    self.assertFalse((path/'output').exists())
                else:
                    self.assertEqual(json.loads(output.getvalue())['plan_binding'],'VALID')

    def test_sample_counts_use_one_slot_and_match_the_schedule_over_multiple_passes(self):
        counts={'0':{'0':7,'1':12},'1':{'0':6,'1':14}}
        rounds,rows=schedule(counts,cap=8,passes=3)
        cfg=dict(pool_counts=counts,subset_cap=8,passes=3,total_rounds=len(rows),rounds_per_pass=rounds)
        with patch('nids_ml.adapters.swarm.full_job.schedule',side_effect=AssertionError('recomputed schedule')):
            for row in rows:
                expected={f'sl-{p}':sum(part['samples'] for part in row['clients'][str(i)].values())
                          for i,p in enumerate(('a','b'))}
                self.assertEqual(samples_for(cfg,row['round_id']),expected)

    def test_616446_per_node_has_151_rounds_and_no_tail_drop(self):
        counts={'0':{'0':76676,'1':539770},'1':{'0':76676,'1':539770}}
        n,rows=schedule(counts);self.assertEqual(n,151)
        for client in counts:
            for y,total in counts[client].items():
                end=0
                for row in rows:
                    p=row['clients'][client][y];self.assertEqual(p['start'],end);end+=p['samples']
                    self.assertLessEqual(sum(v['samples'] for v in row['clients'][client].values()),4096)
                self.assertEqual(end,total)

    def test_tiny_balanced_cap_two_and_rare_class_failure(self):
        n,_=schedule({'0':{'0':2,'1':2},'1':{'0':2,'1':2}},cap=2)
        self.assertEqual(n,2)
        with self.assertRaisesRegex(ValueError,'RARE_CLASS'):
            schedule({'0':{'0':1,'1':10000},'1':{'0':1,'1':10000}})


if __name__=='__main__':unittest.main()
