"""Export authorized frozen pilot rows from verified local catalogs to a new cloud pair."""
import argparse
from contextlib import ExitStack
import hashlib
import hmac
from itertools import groupby, islice
from pathlib import Path
import secrets

from nids_ml.data.catalog import MEMBER_FORMAT, _fingerprint, _member_db
from nids_ml.flows.mapped import PROVENANCE, readonly, require
from nids_ml.ordering.view import _new_json
from nids_ml.pcap.decoder import file_sha256, file_signature
from nids_ml.storage import cloud_pilot as cloud
from nids_ml.storage.partitioned import PartitionReader
from nids_ml.storage.shards import SHARD_ROWS


def take_batches(sequence,count):
    sequence=iter(sequence)
    while batch:=list(islice(sequence,count)):
        yield batch


def source_batches(reader, left_rows, right_rows):
    import h5py
    import numpy as np
    pairs=zip(left_rows,right_rows,strict=True)
    for (dataset,shard), rows in groupby(pairs,lambda pair:pair[0][2:4]):
        source=reader.dataset(dataset)
        path,signature,_=source.identities[shard]
        require(file_signature(path)==signature,'CLOUD_ORIGINAL_SHARD_CHANGED')
        with h5py.File(path,'r') as handle:
            for batch in take_batches(rows,128):
                left=[pair[0] for pair in batch]
                right=[pair[1] for pair in batch]
                require(all(a[:-1]==b[:-1] for a,b in batch),'CLOUD_FROZEN_PAIR_DIFF')
                indices=[row[4] for row in left]
                require(indices==sorted(set(indices)) and all(row[10] in ('train','validation') for row in left),
                        'CLOUD_ORIGINAL_AUTHORIZED_INDEX')
                values=handle['X'][indices]
                require(values.dtype==np.dtype('<f4') and values.shape==(len(left),20,11,1),
                        'CLOUD_ORIGINAL_TENSOR_LAYOUT')
                for a,b,value in zip(left,right,values):
                    require(hashlib.sha256(value.tobytes()).hexdigest()==a[5]
                            and np.isfinite(value).all() and ((value>=0)&(value<=1)).all(),
                            'CLOUD_ORIGINAL_TENSOR_SHA')
                    yield a,b[-1],value
        require(file_signature(path)==signature,'CLOUD_ORIGINAL_SHARD_CHANGED')


def write_shard(path, rows, values):
    import h5py
    import numpy as np
    with h5py.File(path,'x') as handle:
        handle.attrs['format']=cloud.SOURCE
        handle.attrs['label_provenance']=PROVENANCE
        handle.attrs['independent_ground_truth_verified']=False
        data=dict(X=np.stack(values), y=[r[6] for r in rows], group_id=[r[5].encode('ascii') for r in rows],
                  attack_type=[r[7].encode('ascii') for r in rows], tensor_sha256=[r[4].encode('ascii') for r in rows])
        for name,(dtype,tail) in cloud.LAYOUT.items():
            handle.create_dataset(name,data=np.asarray(data[name],dtype=dtype),dtype=dtype,
                                  chunks=(min(64,len(rows)),*tail),compression='gzip',
                                  compression_opts=1,fletcher32=True,track_times=False)
    return dict(filename=path.name,samples=len(rows),bytes=path.stat().st_size,sha256=file_sha256(path))


def fresh_paths(pair,output,private_key):
    pair=Path(pair).resolve()
    output=Path(output).resolve()
    private_key=Path(private_key).resolve()
    require(not private_key.is_relative_to(output) and not output.is_relative_to(pair)
            and not private_key.is_relative_to(pair)
            and not private_key.exists() and not output.exists(),'CLOUD_FRESH_OUTPUT_AND_LOCAL_KEY')
    return pair,output,private_key


def check_parent_indexes(pair, expected):
    require(set(expected)==set(cloud.MODES) and all(
        type(expected[mode]) is str and cloud.HEX.fullmatch(expected[mode])
        and file_sha256(pair/mode/'catalog.sqlite')==expected[mode] for mode in cloud.MODES),
        'CLOUD_APPROVED_PARENT_INDEX_SHA')


def export(pair,workspace,output,private_key,expected_indexes):
    pair,output,private_key=fresh_paths(pair,output,private_key)
    check_parent_indexes(pair,expected_indexes)
    readers=[PartitionReader(pair/mode,workspace) for mode in cloud.MODES]
    require(all(r.manifest['format']==MEMBER_FORMAT for r in readers)
            and readers[0].manifest['pair_id']==readers[1].manifest['pair_id'],'CLOUD_ORIGINAL_FROZEN_PAIR')
    for mode,r in zip(cloud.MODES,readers):
        require(r.manifest['index']['sha256']==expected_indexes[mode],'CLOUD_APPROVED_PARENT_INDEX_SHA')
        require(r.counts('train')=={'0':250,'1':500} and r.counts('validation')=={'0':1480,'1':180358}
                and r.counts('test')=={'0':1475,'1':180462},'CLOUD_ORIGINAL_FROZEN_COUNTS')
    output.mkdir()
    (output/'cloud-data').mkdir()
    key=secrets.token_bytes(32)
    with private_key.open('xb') as f:
        f.write(key)
    source_files=[]
    with ExitStack() as stack:
        input_dbs=[stack.enter_context(readonly(r.index)) for r in readers]
        databases=[]
        for mode in cloud.MODES:
            (output/mode).mkdir()
            db=_member_db(output/mode/'catalog.sqlite')
            stack.callback(db.close)
            db.execute(cloud.SAMPLE_TABLE)
            databases.append(db)
        stream=source_batches(readers[0],*(cloud.authorized_rows(db) for db in input_dbs))
        for shard,chunk in enumerate(take_batches(stream,SHARD_ROWS)):
            rows=[]
            for index,(row,_,_) in enumerate(chunk):
                cloud_id,_,_,_,_,digest,group,y,family,owner,split,left_client=row
                rows.append((cloud_id,'pending',shard,index,digest,cloud.opaque_group(key,group),
                             y,family,owner,1,split,left_client))
            source_files.append(write_shard(output/'cloud-data'/f'flows-{shard:05d}.h5',rows,[r[2] for r in chunk]))
            for c,db in enumerate(databases):
                members=rows if c==0 else [(*row[:-1],r[1]) for row,r in zip(rows,chunk)]
                db.executemany('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',members)
        samples=sum(s['samples'] for s in source_files)
        require(samples==182588,'CLOUD_EXPORT_COUNT')
        manifest_path=output/'cloud-data/manifest.json'
        _new_json(manifest_path,dict(format=cloud.SOURCE,status=cloud.STATUS,samples=samples,
                  shape=[samples,20,11,1],shards=source_files,label_provenance=PROVENANCE,
                  independent_ground_truth_verified=False))
        source_id=file_sha256(manifest_path)
        source=dict(dataset_id=source_id,path_hint='cloud-data',owner=None,shards=source_files)
        members={}
        for mode,db in zip(cloud.MODES,databases):
            db.execute('UPDATE samples SET dataset=?',(source_id,))
            db.executescript(cloud.MEMBER_INDEXES)
            db.commit()
            counts, clients=cloud.count_tables(db)
            members[mode]=dict(format=cloud.MEMBER,status=cloud.STATUS,mode=mode,seed=42,sources=[source],
                               audit=cloud.catalog_summary(db),split_counts=counts,client_counts=clients,
                               statistics={'retained_samples':samples},family_coverage=list(cloud.FAMILIES),
                               label_provenance=PROVENANCE,independent_ground_truth_verified=False,training_ready=True)
    require(members['iid']['audit']['corpus']==members['non-iid']['audit']['corpus'],'CLOUD_SHARED_CORPUS')
    descriptor=dict(policy=cloud.PAIR,source_id=source_id,corpus=members['iid']['audit']['corpus'],
        assignments={m:v['audit']['assignment_sha256'] for m,v in members.items()},
        parent_commitment=hmac.digest(key,b'cloud-pilot/parent/v1\0'+(pair/'manifest.json').read_bytes(),'sha256').hex(),
        test_seal='EXCLUDED_FROM_EXPORT')
    identifier=_fingerprint(descriptor)
    pins={}
    for mode,member in members.items():
        path=output/mode/'catalog.sqlite'
        member.update(pair_id=identifier,index=dict(filename='catalog.sqlite',bytes=path.stat().st_size,sha256=file_sha256(path)))
        member['catalog_id']=cloud.member_identity(member)
        file=path.with_name('manifest.json')
        _new_json(file,member)
        pins[mode]=dict(catalog_id=member['catalog_id'],manifest_sha256=file_sha256(file))
    _new_json(output/'manifest.json',dict(format=cloud.PAIR,status=cloud.STATUS,pair_id=identifier,
                                        descriptor=descriptor,members=pins))
    print(f'{samples} authorized rows exported')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('pair','workspace','output','local-key'):
        parser.add_argument('--'+name,type=Path,required=True)
    for mode in cloud.MODES:
        parser.add_argument('--'+mode+'-index-sha256',required=True)
    args=parser.parse_args()
    export(args.pair,args.workspace,args.output,args.local_key,
           {'iid':args.iid_index_sha256,'non-iid':args.non_iid_index_sha256})


if __name__=='__main__':
    main()
