"""Exercise global dedup/group splits, placement and streamed CNN learning on fixtures.
Kiểm synthetic có kiểm soát; không dùng fixture metrics làm kết quả dataset thật.
"""
from collections import Counter
from contextlib import closing,redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import test_flow_shards as fixtures
from test_demo_pipeline import FixtureDecoder
from nids_ml.data.catalog import (build_catalog,identity,audit,class_counts,build_ddos_partition_pair,
    partition_member_identity,_assignments)
from nids_ml.storage.partitioned import PartitionReader
from nids_ml.training.batched import (BinaryMetrics,StreamTrainer,model_identity,save_checkpoint,
    restore_checkpoint,train_catalog)
from nids_ml.adapters.swarm.contract import CNNTemplate
from nids_ml.pcap.decoder import file_sha256
from nids_ml.cli.large_training import main


class PartitionTests(unittest.TestCase):
    pair_families=('DDoS_HTTP','DDoS_TCP')

    def setUp(self):
        self.fx=fixtures.FlowShardTests();self.fx.setUp();self.work=self.fx.work
    def tearDown(self):self.fx.tearDown()
    def dataset(self,name='shared',shift=0):
        caches=[]
        for suffix,label in (('normal',0),('attack',1)):
            mapping=self.fx.mapping(name+'-'+suffix,label)
            if shift:
                path=str(self.work/'data/raw'/(name+'-'+suffix+'.pcap'))
                FixtureDecoder.records_by_path[path]=[replace(record,fields=tuple(replace(field,
                    show=str(int(field.show)+shift) if field.name=='tcp.ack' else field.show)
                    for field in record.fields)) for record in FixtureDecoder.records_by_path[path]]
            cache,_=self.fx.cache(mapping,name+'-'+suffix+'-cache');caches.append(cache)
        return self.fx.export(caches,name+'-dataset')[0]
    def catalog(self,inputs,name='catalog'):
        out=self.work/'artifacts/runs'/name
        result=build_catalog(inputs,self.work,out)
        return out,result
    def sql(self,catalog,sql):
        with closing(sqlite3.connect(catalog/'catalog.sqlite')) as db:return db.execute(sql).fetchall()
    def refresh_catalog(self,path):
        m=json.loads((path/'manifest.json').read_text());m['index'].update(
            bytes=(path/'catalog.sqlite').stat().st_size,sha256=file_sha256(path/'catalog.sqlite'))
        m['catalog_id']=identity(m);(path/'manifest.json').write_text(json.dumps(m))

    def pair_parent(self,*,include_owners=True):
        inputs=[]
        for source,owner,groups in [('shared',None,12),('local0',0,3),('local1',1,3)]:
            if owner is not None and not include_owners:
                continue
            caches=[]
            for i,family in enumerate(('Normal',*self.pair_families)):
                name=f'{source}-{family}'
                mapping=self.fx.mapping(name,int(i>0),groups=groups,family=family)
                path=str(self.work/'data/raw'/f'{name}.pcap')
                shift=15000*(len(inputs)+1)+3000*i
                FixtureDecoder.records_by_path[path]=[replace(record,fields=tuple(
                    replace(field,show=str(int(field.show)+shift)) if field.name=='tcp.ack' else field
                    for field in record.fields)) for record in FixtureDecoder.records_by_path[path]]
                caches.append(self.fx.cache(mapping,name+'-cache')[0])
            inputs.append((self.fx.export(caches,source+'-dataset')[0],owner))
        parent,m=self.catalog(inputs)
        # Freeze controlled family support in the synthetic parent for allocator tests.
        with closing(sqlite3.connect(parent/'catalog.sqlite')) as db:
            for dataset,owner,family in db.execute(
                    'SELECT DISTINCT dataset,owner,family FROM samples').fetchall():
                groups=db.execute('SELECT DISTINCT group_id FROM samples WHERE dataset=? AND family=? ORDER BY group_id',
                                  (dataset,family)).fetchall()
                for i,(group,) in enumerate(groups):
                    split='train' if i<len(groups)-2 else ('validation' if i==len(groups)-2 else 'test')
                    client=(owner if owner is not None else i%2) if split=='train' else None
                    db.execute('UPDATE samples SET split=?,client=? WHERE group_id=?',(split,client,group))
            db.commit()
            m['split_counts']={s:class_counts(db,s) for s in ('train','validation','test')}
            m['client_counts']={str(c):{s:class_counts(db,s,c) for s in m['split_counts']} for c in (0,1)}
        (parent/'manifest.json').write_text(json.dumps(m),encoding='utf-8')
        self.refresh_catalog(parent)
        return parent

    def pair(self,parent,name='pair',seed=42,families=None):
        path=self.work/'artifacts/runs'/name
        result=build_ddos_partition_pair(parent,self.work,path,attack_families=families or self.pair_families,seed=seed)
        return path,result

    def test_ddos_pair_cli_preserves_same_universe_ownership_and_determinism(self):
        parent=self.pair_parent()
        hashes={name:file_sha256(parent/name) for name in ('manifest.json','catalog.sqlite')}
        path=self.work/'artifacts/runs'/'pair'
        with redirect_stdout(io.StringIO()) as result:
            self.assertEqual(main(['partition-pair','--catalog',str(parent),'--output',str(path),
                '--families',*self.pair_families,'--workspace',str(self.work)]),0,result.getvalue())
        root=json.loads(result.getvalue())
        _,reverse=self.pair(parent,'reverse',families=self.pair_families[::-1])
        _,changed=self.pair(parent,'changed',seed=43)
        self.assertEqual(root['pair_id'],reverse['pair_id'])
        self.assertEqual(root['descriptor']['assignments'],reverse['descriptor']['assignments'])
        self.assertEqual(root['descriptor']['corpus'],changed['descriptor']['corpus'])
        self.assertNotEqual(root['descriptor']['assignments'],changed['descriptor']['assignments'])
        self.assertEqual({name:file_sha256(parent/name) for name in hashes},hashes)
        sql='SELECT id,dataset,shard,row_no,sha,group_id,y,family,owner,split FROM samples ORDER BY id'
        for mode,quota in [('iid',{'Normal':6,'DDoS_HTTP':6,'DDoS_TCP':6}),
                           ('non-iid',{'Normal':6,'DDoS_HTTP':10,'DDoS_TCP':2})]:
            member=path/mode
            self.assertEqual(self.sql(member,sql),self.sql(parent,sql))
            reader=PartitionReader(member,self.work)
            observed=[b for c in (0,1) for b in reader.batches('train',c,batch_size=7)]
            ids=[i for b in observed for i in b['sample_id']]
            self.assertEqual(len(ids),len(set(ids)))
            self.assertEqual(len(ids),sum(reader.counts('train').values()))
            self.assertEqual(self.sql(member,"SELECT count(*) FROM samples WHERE split='train' "
                                     "AND owner IS NOT NULL AND owner!=client"),[(0,)])
            self.assertEqual({s['family']:s['clients'][0]['groups'] for s in reader.manifest['audit']['strata']},quota)
            self.assertTrue(all(not any(v.values()) for v in reader.manifest['audit']['overlap'].values()))

    def test_ddos_pair_infeasible_and_invalid_family_fail_closed(self):
        parent=self.pair_parent(include_owners=False)
        path=self.work/'artifacts/runs'/'rare'
        with self.assertRaisesRegex(ValueError,'TWO_DISTINCT_DDOS_FAMILIES_REQUIRED'):
            self.pair(parent,'invalid',families=('DDoS_HTTP','Backdoor'))
        with self.assertRaisesRegex(ValueError,'DDOS_PARTITION_CONSTRAINT:iid:DDoS_UDP:MIN_GROUPS'):
            self.pair(parent,'rare',families=('DDoS_HTTP','DDoS_UDP'))
        self.assertTrue((path/'FAILED.json').is_file())
        self.assertFalse((path/'manifest.json').exists())
        with self.assertRaisesRegex(ValueError,'INDEPENDENT_REGULAR_FILE_REQUIRED'):
            PartitionReader(path/'iid',self.work)

    def test_ddos_pair_resealed_index_breaks_replay_or_frozen_membership(self):
        parent=self.pair_parent(include_owners=False)
        out,_=self.pair(parent)
        member=out/'iid'
        index=member/'catalog.sqlite'
        root=out/'manifest.json'
        original=root.read_bytes()
        root.rename(out/'manifest.offline')
        with self.assertRaises(ValueError):
            PartitionReader(member,self.work)
        root.write_bytes(original)
        member_manifest=member/'manifest.json'
        original_member=member_manifest.read_bytes()
        original_index=index.read_bytes()
        for mutation,error in (
                ("UPDATE samples SET client=1-client WHERE split='train' AND family='Normal'",
                 'DDOS_ASSIGNMENT_REPLAY_MISMATCH'),
                ("UPDATE samples SET split=CASE split WHEN 'test' THEN 'validation' ELSE 'test' END "
                 "WHERE family='Normal' AND split IN ('validation','test')",
                 'DDOS_MEMBER_AUDIT_OR_FROZEN_CORPUS_MISMATCH'),
                ("DELETE FROM samples WHERE id=(SELECT min(id) FROM samples WHERE split='test')",
                 'DDOS_CAPTURE_LINEAGE_MISMATCH')):
            with self.subTest(error=error):
                index.write_bytes(original_index);member_manifest.write_bytes(original_member);root.write_bytes(original)
                with closing(sqlite3.connect(index)) as db:
                    db.execute(mutation);db.commit()
                with self.assertRaisesRegex(ValueError,'CATALOG_INDEX_SHA256'):
                    PartitionReader(member,self.work)
                manifest=json.loads(original_member)
                manifest['index'].update(sha256=file_sha256(index),bytes=index.stat().st_size)
                manifest['catalog_id']=partition_member_identity(manifest)
                member_manifest.write_text(json.dumps(manifest),encoding='utf-8')
                seal=json.loads(original)
                seal['members']['iid'].update(catalog_id=manifest['catalog_id'],
                    index_sha256=manifest['index']['sha256'],manifest_sha256=file_sha256(member_manifest))
                root.write_text(json.dumps(seal),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,error):
                    PartitionReader(member,self.work)

    def test_ddos_pair_owner_quota_and_large_group_cannot_be_relaxed(self):
        for owner,weight,error in [(0,1,'OWNER_QUOTA'),(None,60,'SAMPLE_SHARE')]:
            with self.subTest(error=error),closing(sqlite3.connect(':memory:')) as db:
                db.execute('CREATE TABLE samples(group_id TEXT,owner INTEGER,client INTEGER,split TEXT,family TEXT)')
                for g in range(10):
                    db.executemany('INSERT INTO samples VALUES(?,?,NULL,?,?)',
                        [(str(g),owner if g<6 else None,'train','Normal')]*(weight if g==0 else 1))
                with self.assertRaisesRegex(ValueError,'DDOS_PARTITION_CONSTRAINT:iid:Normal:'+error):
                    list(_assignments(db,self.pair_families,'iid',42))

    def test_ddos_pair_incomplete_publication_with_first_member_is_rejected(self):
        from nids_ml.data.catalog import _new_json
        parent=self.pair_parent(include_owners=False)
        def publish(path,value):
            if path.parent.name=='non-iid' and path.name=='manifest.json':
                raise OSError('fixture interrupted second member publish')
            _new_json(path,value)
        with patch('nids_ml.data.catalog._new_json',side_effect=publish):
            with self.assertRaisesRegex(OSError,'interrupted second member'):
                self.pair(parent)
        path=self.work/'artifacts/runs/pair'
        self.assertTrue((path/'iid/manifest.json').is_file())
        self.assertFalse((path/'manifest.json').exists())
        with self.assertRaisesRegex(ValueError,'FAILED_ARTIFACT'):
            PartitionReader(path/'iid',self.work)
    def alter_sample(self,dataset,row,*,copy_x=None,label=None,group=None,family=None):
        import h5py
        with h5py.File(dataset/'flows-00000.h5','r+') as h:
            meta=json.loads(h['metadata'][row].tobytes())
            if copy_x is not None:h['X'][row]=copy_x
            if label is not None:
                h['y'][row]=label;meta['y']=label
                meta['attack_type']='Normal' if label==0 else 'Backdoor';meta['attack_types']=[meta['attack_type']]
                h['attack_type'][row]=meta['attack_type'].encode()
            if family is not None:
                meta['attack_type']=family;meta['attack_types']=[family]
                h['attack_type'][row]=family.encode()
            if group is not None:
                meta['core']['flow_tuple']=group
                gid=hashlib.sha256((meta['core']['capture']['capture_sha256']+
                    json.dumps(group,separators=(',',':'))).encode()).hexdigest()
                meta['group_id']=gid;h['group_id'][row]=gid.encode()
            sha=hashlib.sha256(h['X'][row].astype('<f4',copy=False).tobytes()).hexdigest()
            meta['tensor_sha256']=sha;h['tensor_sha256'][row]=sha.encode()
            h['metadata'][row]=json.dumps(meta,sort_keys=True,separators=(',',':')).encode()
        self.fx.refresh_shard(dataset)
        if label is not None or family is not None:
            with h5py.File(dataset/'flows-00000.h5','r') as h:
                counts=Counter(str(int(y)) for y in h['y'][:]);families=Counter(f.decode() for f in h['attack_type'][:])
            m=json.loads((dataset/'manifest.json').read_text());m['label_counts']=dict(counts);m['attack_type_counts']=dict(families)
            (dataset/'manifest.json').write_text(json.dumps(m))

    def test_connection_split_both_clients_both_classes_and_stream_counts(self):
        path,m=self.catalog([(self.dataset(),None)]);reader=PartitionReader(path,self.work,scratch=path)
        self.assertTrue(m['training_ready']);self.assertEqual(m['statistics']['retained_samples'],48)
        all_ids=set();train_groups=[]
        for client in (0,1):
            ids=set();groups=set()
            for batch in reader.batches('train',client,batch_size=5,epoch=0):
                self.assertLessEqual(len(batch['y']),5);ids.update(batch['sample_id']);groups.update(batch['group_id'])
            self.assertFalse(all_ids&ids);all_ids|=ids;train_groups.append(groups)
            self.assertEqual(set(reader.counts('train',client)),{'0','1'})
        self.assertFalse(train_groups[0]&train_groups[1])
        folds={s:{g for b in reader.batches(s,batch_size=7) for g in b['group_id']} for s in ('train','validation','test')}
        self.assertFalse(folds['train']&folds['test']);self.assertFalse(folds['train']&folds['validation'])
        self.assertFalse(folds['validation']&folds['test'])

    def test_deterministic_catalog_and_epoch_shuffle_preserve_membership(self):
        a=self.dataset();b=self.dataset('other',shift=10000)
        first,m=self.catalog([(a,None),(b,None)],'first');second,n=self.catalog([(b,None),(a,None)],'second')
        self.assertEqual(m['catalog_id'],n['catalog_id']);self.assertEqual(m['index'],n['index'])
        reader=PartitionReader(first,self.work,scratch=first)
        order=lambda epoch:[v for batch in reader.batches('train',0,epoch=epoch,batch_size=4) for v in batch['sample_id']]
        self.assertEqual(order(0),order(0));self.assertNotEqual(order(0),order(1));self.assertEqual(set(order(0)),set(order(1)))

    def test_global_cross_group_label_duplicates_are_excluded_before_split(self):
        import h5py
        dataset=self.dataset()
        with h5py.File(dataset/'flows-00000.h5','r') as h:
            first=next(i for i in range(len(h['y'])) if h['y'][i]==0)
            other=next(i for i in range(len(h['y'])) if h['y'][i]==1)
            value=h['X'][first]
        self.alter_sample(dataset,other,copy_x=value)
        path,m=self.catalog([(dataset,None)])
        self.assertEqual(m['statistics']['excluded_cross_group_or_conflicting_tensor_patterns'],1)
        self.assertGreaterEqual(m['statistics']['excluded_samples'],2)
        sha=hashlib.sha256(value.astype('<f4',copy=False).tobytes()).hexdigest()
        self.assertEqual(self.sql(path,"SELECT count(*) FROM samples WHERE eligible=1 AND sha='"+sha+"'"),[(0,)])

    def test_within_connection_duplicates_keep_one_and_mixed_groups_are_excluded(self):
        import h5py
        dataset=self.dataset()
        with h5py.File(dataset/'flows-00000.h5','r') as h:
            groups={}
            for i,g in enumerate(h['group_id'][:]):groups.setdefault(g.decode(),[]).append(i)
            indices=next(v for v in groups.values() if int(h['y'][v[0]])==0)
            value=h['X'][indices[0]]
        self.alter_sample(dataset,indices[1],copy_x=value)
        first,m=self.catalog([(dataset,None)],'dedup')
        self.assertEqual(m['statistics']['excluded_samples'],1)
        self.alter_sample(dataset,indices[2],label=1)
        second,n=self.catalog([(dataset,None)],'mixed')
        self.assertEqual(n['statistics']['excluded_mixed_label_groups'],1)
        self.assertGreaterEqual(n['statistics']['excluded_samples'],3)

    def test_p2d3_dedup_preserves_same_sha_mixed_family_witness(self):
        import h5py
        dataset=self.dataset()
        with h5py.File(dataset/'flows-00000.h5','r') as h:
            groups={}
            for i in range(len(h['y'])):
                if h['y'][i]==1:
                    groups.setdefault(h['group_id'][i].decode(),[]).append(i)
            group,indices=next(iter(groups.items()))
            tensor=h['X'][indices[0]]
        self.alter_sample(dataset,indices[1],copy_x=tensor,family='DDoS_TCP')
        old,_=self.catalog([(dataset,None)],'legacy-family-witness')
        with closing(sqlite3.connect(old/'catalog.sqlite')) as db:
            self.assertEqual(db.execute('SELECT count(DISTINCT family) FROM samples WHERE group_id=?',(group,)).fetchone(),(1,))
        out=self.work/'artifacts/runs/pure-catalog'
        manifest=build_catalog([(dataset,None)],self.work,out,pilot_dedup=True)
        with closing(sqlite3.connect(out/'catalog.sqlite')) as db:
            witness=db.execute('SELECT family,disposition,count(*) FROM dedup_ledger WHERE group_id=? '
                               'GROUP BY family,disposition ORDER BY family',(group,)).fetchall()
            self.assertEqual(witness,[('DDoS_HTTP','MIXED_FAMILY_GROUP',2),('DDoS_TCP','MIXED_FAMILY_GROUP',1)])
            self.assertEqual(db.execute('SELECT count(*) FROM samples WHERE group_id=?',(group,)).fetchone(),(0,))
        self.assertEqual(manifest['deduplication']['dispositions']['MIXED_FAMILY_GROUP'],3)

    def test_p2d3_capped_pair_preserves_frozen_folds_and_exact_assignment(self):
        parent=self.pair_parent(include_owners=False)
        manifest=json.loads((parent/'manifest.json').read_text())
        with closing(sqlite3.connect(parent/'catalog.sqlite')) as db:
            db.execute("DELETE FROM samples WHERE split='train' AND id NOT IN "
                       "(SELECT min(id) FROM samples WHERE split='train' GROUP BY group_id)")
            db.commit()
            manifest['split_counts']={s:class_counts(db,s) for s in ('train','validation','test')}
            manifest['client_counts']={str(c):{s:class_counts(db,s,c) for s in manifest['split_counts']} for c in (0,1)}
            manifest['statistics']['retained_samples']=db.execute('SELECT count(*) FROM samples').fetchone()[0]
        (parent/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        self.refresh_catalog(parent)
        out=self.work/'artifacts/runs/capped'
        result=build_ddos_partition_pair(parent,self.work,out,attack_families=self.pair_families,train_samples_per_family=10)
        replay=build_ddos_partition_pair(parent,self.work,self.work/'artifacts/runs/capped-replay',
                                         attack_families=self.pair_families[::-1],train_samples_per_family=10)
        self.assertEqual(result['pair_id'],replay['pair_id'])
        for mode,target in [('iid',(5,5,5)),('non-iid',(5,8,2))]:
            reader=PartitionReader(out/mode,self.work)
            actual=tuple(s['clients'][0]['samples'] for s in reader.manifest['audit']['strata'])
            self.assertEqual(actual,target)
            self.assertEqual(sum(reader.counts('train',0).values()),15)
            self.assertEqual(self.sql(out/mode,"SELECT id,sha,group_id,split FROM samples WHERE split!='train' ORDER BY id"),
                             self.sql(parent,"SELECT id,sha,group_id,split FROM samples WHERE split!='train' ORDER BY id"))
        self.assertEqual(self.sql(out/'iid',"SELECT id FROM samples WHERE split='train' ORDER BY id"),
                         self.sql(out/'non-iid',"SELECT id FROM samples WHERE split='train' ORDER BY id"))
        with self.assertRaisesRegex(ValueError,'PILOT_COHORT_INFEASIBLE'):
            build_ddos_partition_pair(parent,self.work,self.work/'artifacts/runs/capped-insufficient',
                                      attack_families=self.pair_families,train_samples_per_family=20)

    def test_insufficient_groups_does_not_fallback_to_row_split(self):
        import h5py
        dataset=self.dataset()
        with h5py.File(dataset/'flows-00000.h5','r') as h:
            rows=[i for i,y in enumerate(h['y'][:]) if int(y)==0]
            group=json.loads(h['metadata'][rows[0]].tobytes())['core']['flow_tuple']
        for row in rows:self.alter_sample(dataset,row,group=group)
        with self.assertRaisesRegex(ValueError,'INSUFFICIENT_CONNECTION_GROUPS'):self.catalog([(dataset,None)])
        out=self.work/'artifacts/runs/catalog';self.assertTrue((out/'FAILED.json').exists());self.assertFalse((out/'manifest.json').exists())

    def test_local_owners_are_respected_and_missing_remote_source_is_not_read(self):
        a=self.dataset('node0');b=self.dataset('node1',shift=10000)
        path,m=self.catalog([(a,0),(b,1)])
        reader=PartitionReader(path,self.work,scratch=path)
        ids0={v for batch in reader.batches('train',0) for v in batch['sha']}
        self.assertTrue(ids0)
        b_id=file_sha256(b/'manifest.json')
        limited=PartitionReader(path,self.work,sources={b_id:self.work/'not-present'})
        self.assertTrue(list(limited.batches('train',0)))
        with self.assertRaisesRegex(ValueError,'LOCAL_DATASET_MISSING'):limited.preflight('train',1)

    def test_owner_conflict_duplicate_inputs_invalid_owner_and_bad_source(self):
        dataset=self.dataset()
        with self.assertRaisesRegex(ValueError,'DUPLICATE_INPUT'):self.catalog([(dataset,None),(dataset,None)])
        with self.assertRaisesRegex(ValueError,'INPUT_OWNER'):self.catalog([(dataset,True)])
        copy=self.work/'artifacts/runs/copy';shutil.copytree(dataset,copy)
        m=json.loads((copy/'manifest.json').read_text());m['resources']['fixture_only']='different-manifest'
        (copy/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'GROUP_OWNER_CONFLICT'):self.catalog([(dataset,None),(copy,0)],'conflict')
        with self.assertRaises(ValueError):PartitionReader(self.work/'missing',self.work)

    def test_catalog_tampering_and_claimed_counts_fail_closed(self):
        dataset=self.dataset();path,m=self.catalog([(dataset,None)])
        with closing(sqlite3.connect(path/'catalog.sqlite')) as db:
            group=db.execute("SELECT group_id FROM samples WHERE split='train' GROUP BY group_id HAVING count(*)>1 LIMIT 1").fetchone()[0]
            db.execute("UPDATE samples SET split='test',client=NULL WHERE id=(SELECT min(id) FROM samples WHERE group_id=?)",(group,));db.commit()
        with self.assertRaisesRegex(ValueError,'INDEX_SHA256'):PartitionReader(path,self.work)
        self.refresh_catalog(path)
        with self.assertRaisesRegex(ValueError,'CONNECTION_LEAKAGE'):PartitionReader(path,self.work)

    def test_local_source_override_catalog_row_validation_and_budget_guards(self):
        dataset=self.dataset();path,m=self.catalog([(dataset,None)])
        source_id=m['sources'][0]['dataset_id']
        reader=PartitionReader(path,self.work,sources={source_id:dataset})
        self.assertTrue(list(reader.batches('test',batch_size=3)))
        with self.assertRaises(ValueError):PartitionReader(path,self.work,sources={'unknown':dataset})
        for size in (True,0,129):
            with self.assertRaises(ValueError):list(reader.batches('train',batch_size=size))
        with self.assertRaisesRegex(ValueError,'SCRATCH'):list(reader.batches('train',epoch=0))
        with closing(sqlite3.connect(path/'catalog.sqlite')) as db:
            db.execute('UPDATE samples SET row_no=-1 WHERE id=(SELECT min(id) FROM samples WHERE eligible=1)');db.commit()
        self.refresh_catalog(path);reader=PartitionReader(path,self.work)
        with self.assertRaisesRegex(ValueError,'LOCATION'):list(reader.batches('train'))

    def test_shuffle_early_close_restores_temp_directory_and_releases_files(self):
        dataset=self.dataset();path,_=self.catalog([(dataset,None)])
        reader=PartitionReader(path,self.work,scratch=path)
        with closing(sqlite3.connect(':memory:')) as db:before=db.execute('PRAGMA temp_store_directory').fetchone()
        batches=reader.batches('train',epoch=0);next(batches);batches.close()
        with closing(sqlite3.connect(':memory:')) as db:after=db.execute('PRAGMA temp_store_directory').fetchone()
        self.assertEqual(before,after)

    def test_cli_inspect_counts_are_read_from_selected_rows(self):
        path,m=self.catalog([(self.dataset(),None)])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(['inspect','--catalog',str(path),'--workspace',str(self.work),'--client','0']),0)
        result=json.loads(out.getvalue());self.assertEqual(result['observed'],m['client_counts']['0'])

    def test_missing_local_data_stops_before_creating_a_trainer_and_no_overwrite(self):
        dataset=self.dataset();path,m=self.catalog([(dataset,None)])
        with self.assertRaises(ValueError):self.catalog([(dataset,None)])
        missing={m['sources'][0]['dataset_id']:self.work/'missing-data'}
        with patch('nids_ml.training.batched.StreamTrainer') as trainer:
            with self.assertRaisesRegex(ValueError,'LOCAL_DATASET_MISSING'):
                train_catalog(path,self.work,self.work/'artifacts/runs/failed-train',sources=missing)
            trainer.assert_not_called()
        self.assertTrue((self.work/'artifacts/runs/failed-train/FAILED.json').exists())

    def test_group_lineage_and_feature_contract_cannot_be_forged(self):
        import h5py
        dataset=self.dataset()
        with h5py.File(dataset/'flows-00000.h5','r+') as h:
            meta=json.loads(h['metadata'][0].tobytes());meta['core']['flow_tuple'][1]+=1
            h['metadata'][0]=json.dumps(meta,separators=(',',':')).encode()
        self.fx.refresh_shard(dataset)
        with self.assertRaisesRegex(ValueError,'CONNECTION_GROUP_IDENTITY'):self.catalog([(dataset,None)],'bad-group')
        m=json.loads((dataset/'manifest.json').read_text());m['feature_configuration']['window_seconds']=True
        (dataset/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'FEATURE_CONFIGURATION'):self.catalog([(dataset,None)],'bad-feature')

    def test_streamed_metrics_and_per_family_missing_data_semantics(self):
        import numpy as np
        from nids_ml.training.demo import metrics
        y=np.asarray([0,1,0,1]);p=np.asarray([.1,.9,.7,.3],dtype='float32')
        total=BinaryMetrics();total.update(y[:2],p[:2]);total.update(y[2:],p[2:]);result=total.report();expected=metrics(y,p)
        for key in ('loss','accuracy','precision','recall','f1','false_positive_rate'):
            self.assertAlmostEqual(result[key],expected[key],places=7)
        self.assertEqual(BinaryMetrics().report(),dict(status='NOT_EVALUATED',samples=0))
        normal=BinaryMetrics();normal.update([0],[.1]);self.assertIsNone(normal.report()['recall'])

    def test_batch_training_checkpoint_and_new_nids_identity(self):
        path,m=self.catalog([(self.dataset(),None)])
        output=self.work/'artifacts/runs/training'
        result=train_catalog(path,self.work,output,client=0,epochs=1,batch_size=5)
        self.assertEqual(result['status'],'PASS_NIDS_BATCH_TRAINING')
        self.assertEqual(result['checkpoint_restore_max_prediction_error'],0.)
        self.assertNotEqual(model_identity(),CNNTemplate().identity)
        self.assertEqual(set(result['test']['per_family']),set(m['family_coverage']))
        with self.assertRaises(ValueError):restore_checkpoint(output,expected_catalog_id='wrong')
        with (output/'weights.bin').open('r+b') as stream:stream.write(b'\xff'*4)
        with self.assertRaisesRegex(ValueError,'SHA256'):restore_checkpoint(output)

    def test_two_local_clients_two_numeric_rounds_use_applied_global_weights(self):
        import numpy as np
        path,m=self.catalog([(self.dataset(),None)]);reader=PartitionReader(path,self.work,scratch=path)
        trainers=[StreamTrainer(42),StreamTrainer(42)]
        initial=trainers[0].get_weights()
        for trainer in trainers:trainer.set_weights(initial)
        for epoch in (0,1):
            base=[v.copy() for v in trainers[0].get_weights()]
            reports=[t.train_epoch(reader,c,batch_size=5,epoch=epoch) for c,t in enumerate(trainers)]
            expected=hashlib.sha256(b''.join(v.tobytes() for v in base)).hexdigest()
            self.assertTrue(all(r['initial_tensor_sha256']==expected for r in reports))
            samples=[r['samples'] for r in reports];total=sum(samples)
            globals=[sum(t.get_weights()[i].astype('float64')*n for t,n in zip(trainers,samples))/total for i in range(4)]
            for trainer in trainers:
                trainer.set_weights([v.astype('float32') for v in globals]);self.assertEqual(trainer.steps,0)
            for left,right in zip(trainers[0].get_weights(),trainers[1].get_weights()):np.testing.assert_array_equal(left,right)

    def test_weight_dtype_nonfinite_and_pilot_identity_are_rejected(self):
        import numpy as np
        trainer=StreamTrainer();weights=list(trainer.get_weights());weights[0]=weights[0].astype('float64')
        with self.assertRaises(ValueError):trainer.set_weights(weights)
        path=self.work/'artifacts/runs/checkpoint';path.mkdir()
        save_checkpoint(trainer,path,'sha256:'+'a'*64)
        m=json.loads((path/'checkpoint.json').read_text());m['model_id']=CNNTemplate().identity
        (path/'checkpoint.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'NIDS_CHECKPOINT_MODEL'):restore_checkpoint(path)
        m['model_id']=model_identity()
        binary=path/'weights.bin';raw=binary.read_bytes();raw=np.asarray([np.nan],dtype='<f4').tobytes()+raw[4:]
        binary.write_bytes(raw);m['weights_sha256']=hashlib.sha256(raw).hexdigest();(path/'checkpoint.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'WEIGHT_SHAPE_DTYPE'):restore_checkpoint(path)


if __name__=='__main__':unittest.main()
