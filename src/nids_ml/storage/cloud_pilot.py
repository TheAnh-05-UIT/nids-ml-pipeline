"""Metadata-minimized, two-fold transport for a frozen N20 pilot."""
import hmac
import re

from nids_ml.data.catalog import (
    CORPUS_COLUMNS, MEMBER_INDEXES, MODES, SAMPLE_TABLE, SPLITS,
    _fingerprint, _overlap, _rows_digest, audit, class_counts,
)
from nids_ml.flows.mapped import read_manifest, require
from nids_ml.pcap.decoder import file_sha256
from . import shards

PAIR = 'nids-cloud-pilot-pair/1.0.0'
MEMBER = 'nids-cloud-pilot-catalog/1.0.0'
SOURCE = 'nids-cloud-pilot-shards/1.0.0'
STATUS = 'COMPLETE_CLOUD_PILOT'
LAYOUT = {key: shards.LAYOUT[key] for key in ('X','y','group_id','attack_type','tensor_sha256')}
FAMILIES = ('Normal', 'DDoS_HTTP', 'DDoS_TCP')
HEX = re.compile(r'[a-f0-9]{64}')


def opaque_group(key, original):
    require(len(key) == 32 and HEX.fullmatch(original), 'CLOUD_GROUP_INPUT')
    return hmac.digest(key, b'cloud-pilot/group/v1\0' + original.encode('ascii'), 'sha256').hex()


def authorized_rows(db):
    """Dense IDs preserve original-ID order. Output follows physical batch order."""
    return db.execute(
        'SELECT row_number() OVER (ORDER BY id),id,dataset,shard,row_no,sha,group_id,y,family,owner,split,client '
        "FROM samples WHERE eligible=1 AND split IN ('train','validation') ORDER BY dataset,shard,row_no"
    )


class CloudShardReader(shards.FlowShardReader):
    """Read only the approved pilot shard layout and reject extra HDF5 metadata."""
    format = SOURCE
    completion_status = STATUS
    layout = LAYOUT

    def _manifest_scope(self, manifest):
        require(set(manifest) == {'format','status','shape','samples','shards','label_provenance',
                                  'independent_ground_truth_verified'}, 'CLOUD_SOURCE_FIELDS')
        require(type(manifest['shards']) is list and all(
            set(item) == {'filename','samples','bytes','sha256'} for item in manifest['shards']),
            'CLOUD_SHARD_FIELDS')
        require({p.name for p in self.directory.iterdir()} ==
                {'manifest.json', *(item['filename'] for item in manifest['shards'])}, 'CLOUD_SOURCE_FILES')

    def _check_extra_layout(self, handle):
        require(set(handle.attrs) == {'format', 'label_provenance', 'independent_ground_truth_verified'}
                and handle.userblock_size == 0 and all(not handle[key].attrs for key in self.layout),
                'CLOUD_HDF5_EXTRA_METADATA')


def member_identity(manifest):
    return _fingerprint({k:v for k,v in manifest.items() if k != 'catalog_id'})


def catalog_summary(db):
    tables = dict(db.execute('SELECT name,sql FROM sqlite_master ORDER BY name'))
    expected = {'samples':SAMPLE_TABLE}
    for statement in MEMBER_INDEXES.split(';'):
        if statement.strip():
            words=statement.split()
            expected[words[words.index('INDEX')+1]]=statement.strip()
    require(tables == expected, 'CLOUD_INDEX_SCHEMA')
    require(db.execute('PRAGMA quick_check').fetchall() == [('ok',)], 'CLOUD_INDEX_INTEGRITY')
    db.create_function('valid_hash', 1, lambda v: int(isinstance(v,str) and HEX.fullmatch(v) is not None))
    require(db.execute(
        "SELECT 1 FROM samples WHERE eligible IS NOT 1 OR split NOT IN ('train','validation') OR split IS NULL "
        "OR valid_hash(sha)!=1 OR valid_hash(group_id)!=1 OR valid_hash(dataset)!=1 "
        "OR typeof(shard)!='integer' OR shard<0 OR typeof(row_no)!='integer' OR row_no<0 "
        "OR typeof(y)!='integer' OR y NOT IN (0,1) OR family IS NULL OR family NOT IN (?,?,?) "
        "OR (y=0)!=(family='Normal') OR owner IS NOT NULL "
        "OR (split='train' AND (typeof(client)!='integer' OR client NOT IN (0,1))) "
        "OR (split='validation' AND client IS NOT NULL) LIMIT 1", FAMILIES).fetchone() is None,
        'CLOUD_INDEX_ROWS')
    count,low,high = db.execute('SELECT COUNT(*),MIN(id),MAX(id) FROM samples').fetchone()
    require(count > 0 and (low,high) == (1,count), 'CLOUD_DENSE_SAMPLE_IDS')
    audit(db,required_splits=('train','validation'))
    overlap=_overlap(db)
    require(db.execute('SELECT 1 FROM samples GROUP BY sha HAVING count(*)!=1 LIMIT 1').fetchone() is None,
            'CLOUD_DUPLICATE_TENSOR')
    require(db.execute('SELECT 1 FROM samples GROUP BY group_id HAVING count(DISTINCT family)!=1 LIMIT 1')
            .fetchone() is None, 'CLOUD_GROUP_FAMILY')
    corpus={s:_rows_digest(db.execute(
        f'SELECT {CORPUS_COLUMNS} FROM samples WHERE split=? ORDER BY id',(s,))) for s in SPLITS}
    corpus['all']=_rows_digest(db.execute(f'SELECT {CORPUS_COLUMNS} FROM samples ORDER BY id'))
    histogram=dict(train={f:[0,0] for f in FAMILIES},validation={f:0 for f in FAMILIES})
    for split,client,family,n in db.execute('SELECT split,client,family,count(*) FROM samples GROUP BY split,client,family'):
        if split=='train':
            histogram[split][family][client]=n
        else:
            histogram[split][family]=n
    return dict(corpus=corpus,overlap=overlap,histogram=histogram,
                assignment_sha256=_rows_digest(db.execute("SELECT id,client FROM samples WHERE split='train' ORDER BY id")))


def check_member_pins(directory, manifest):
    parent=read_manifest(directory.parent)
    require(set(parent)=={'format','status','pair_id','descriptor','members'} and parent['format']==PAIR
            and parent['status']==STATUS and directory.name==manifest['mode']
            and set(parent['members'])==set(MODES), 'CLOUD_PAIR_FIELDS')
    descriptor=parent['descriptor']
    require(set(descriptor)=={'policy','source_id','corpus','assignments','parent_commitment','test_seal'}
            and descriptor['policy']==PAIR and descriptor['source_id']==manifest['sources'][0]['dataset_id']
            and descriptor['test_seal']=='EXCLUDED_FROM_EXPORT' and HEX.fullmatch(descriptor['parent_commitment'])
            and set(descriptor['assignments'])==set(MODES)
            and manifest['pair_id']==parent['pair_id']==_fingerprint(descriptor), 'CLOUD_PAIR_BINDING')
    for mode,pin in parent['members'].items():
        require(set(pin)=={'catalog_id','manifest_sha256'}
                and file_sha256(directory.parent/mode/'manifest.json')==pin['manifest_sha256'],
                'CLOUD_PAIR_MEMBER_PIN')
    require(parent['members'][manifest['mode']]['catalog_id']==manifest['catalog_id'], 'CLOUD_CATALOG_PIN')
    return descriptor


def verify_member(directory, manifest, db):
    fields={'format','status','catalog_id','pair_id','seed','mode','index','audit','split_counts',
            'client_counts','statistics','sources','training_ready','label_provenance',
            'independent_ground_truth_verified','family_coverage'}
    require(set(manifest)==fields and manifest['mode'] in MODES and manifest['seed']==42
            and manifest['family_coverage']==list(FAMILIES), 'CLOUD_MEMBER_FIELDS')
    require(set(manifest['index'])=={'filename','bytes','sha256'}
            and set(manifest['statistics'])=={'retained_samples'}, 'CLOUD_MEMBER_METADATA')
    require(len(manifest['sources'])==1, 'CLOUD_SINGLE_SOURCE')
    source,=manifest['sources']
    require(set(source)=={'dataset_id','owner','path_hint','shards'} and source['owner'] is None
            and source['path_hint']=='cloud-data' and HEX.fullmatch(source['dataset_id']), 'CLOUD_SOURCE_BINDING')
    require({p.name for p in directory.iterdir()}=={'manifest.json','catalog.sqlite'}, 'CLOUD_CATALOG_FILES')
    descriptor=check_member_pins(directory,manifest)
    summary=catalog_summary(db)
    require(summary==manifest['audit'] and summary['corpus']==descriptor['corpus']
            and summary['assignment_sha256']==descriptor['assignments'][manifest['mode']], 'CLOUD_CATALOG_AUDIT')
    actual=db.execute('SELECT dataset,shard,count(*),min(row_no),max(row_no) FROM samples '
                      'GROUP BY dataset,shard ORDER BY dataset,shard').fetchall()
    expected=[(source['dataset_id'],i,s['samples'],0,s['samples']-1) for i,s in enumerate(source['shards'])]
    require(actual==expected, 'CLOUD_SOURCE_COMPLETE_ROW_COVERAGE')


def count_tables(db):
    return ({s:class_counts(db,s) for s in SPLITS},
            {str(c):{s:class_counts(db,s,c) for s in SPLITS} for c in (0,1)})
