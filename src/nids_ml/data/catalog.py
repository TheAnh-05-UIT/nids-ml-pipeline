"""Build mapped flow catalogs and auditable group-exclusive IID and Non-IID partitions."""
from collections import Counter,OrderedDict
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from nids_ml.flows.features import configuration
from nids_ml.flows.mapped import new_output,read_manifest,readonly,require,PROVENANCE
from nids_ml.alignment.large import ATTACK_TYPES
from nids_ml.labeling.contracts import canonical_bytes
from nids_ml.ordering.view import _new_json
from nids_ml.pcap.decoder import regular_file,file_sha256
from nids_ml.storage.shards import FlowShardReader

FORMAT='nids-connection-catalog/1.0.0'
SPLITS=('train','validation','test')
HEX=re.compile('[a-f0-9]{64}')


def identity(manifest):
    """Hash the catalog manifest with its identity field excluded."""
    value=dict(format=FORMAT,seed=manifest['seed'],index_sha256=manifest['index']['sha256'],
        sources=[dict(dataset_id=s['dataset_id'],owner=s['owner']) for s in manifest['sources']],
        policy='EXCLUDE_CROSS_GROUP_OR_LABEL_DUPLICATES; KEEP_ONE_WITHIN_GROUP; GROUP_HOLDOUT_70_15_15')
    if 'deduplication' in manifest:
        value['deduplication']=manifest['deduplication']
    return 'sha256:'+hashlib.sha256(canonical_bytes(value)).hexdigest()


def class_counts(db,split,client=None):
    """Return eligible binary-label counts for a split and optional client."""
    where='eligible=1 AND split=?'
    args=[split]
    if client is not None:
        where+=' AND client=?' if split=='train' else ' AND (owner IS NULL OR owner=?)'
        args.append(client)
    return {str(y):n for y,n in db.execute('SELECT y,count(*) FROM samples WHERE '+where+' GROUP BY y',args)}


def audit(db, *, required_splits=SPLITS):
    """Reject duplicate tensors, cross-split groups, or invalid client assignments in the catalog."""
    require(db.execute("SELECT count(*) FROM samples WHERE eligible=1 AND (split NOT IN ('train','validation','test') "
        "OR split IS NULL OR (split='train' AND (client IS NULL OR client NOT IN (0,1))) "
        "OR (split!='train' AND client IS NOT NULL))").fetchone()[0]==0,'INVALID_SPLIT_ASSIGNMENT')
    require(not db.execute('SELECT sha FROM samples WHERE eligible=1 GROUP BY sha HAVING count(*)>1 LIMIT 1').fetchone(),
            'EXACT_TENSOR_DUPLICATE_RETAINED')
    require(not db.execute('SELECT group_id FROM samples WHERE eligible=1 GROUP BY group_id '
        'HAVING count(DISTINCT split)>1 OR count(DISTINCT coalesce(client,-1))>1 LIMIT 1').fetchone(),'CONNECTION_LEAKAGE')
    require(db.execute('SELECT count(*) FROM samples WHERE eligible=1 AND split=\'train\' '
        'AND owner IS NOT NULL AND owner!=client').fetchone()[0]==0,'CLIENT_PLACEMENT_VIOLATION')

    for split in required_splits:
        require(set(class_counts(db,split))=={'0','1'},'GLOBAL_HOLDOUT_MISSING_CLASS:'+split)
        for client in (0,1):
            require(set(class_counts(db,split,client))=={'0','1'},'CLIENT_OR_LOCAL_HOLDOUT_MISSING_CLASS:'+str(client)+':'+split)


def _pilot_deduplicate(db):
    """Resolve repeated or conflicting flow rows before the pilot split is allocated."""
    db.executescript("""
        CREATE INDEX ledger_group ON dedup_ledger(group_id);
        CREATE TEMP TABLE quarantined_groups AS
          SELECT group_id, CASE WHEN count(DISTINCT y)>1 THEN 'MIXED_BINARY_GROUP'
                                ELSE 'MIXED_FAMILY_GROUP' END AS reason
          FROM dedup_ledger GROUP BY group_id
          HAVING count(DISTINCT y)>1 OR count(DISTINCT family)>1;
        CREATE UNIQUE INDEX quarantine_key ON quarantined_groups(group_id);
    """)
    require(not db.execute("SELECT 1 FROM dedup_ledger GROUP BY group_id "
        "HAVING count(DISTINCT coalesce(owner,-1))>1 LIMIT 1").fetchone(),'GROUP_OWNER_CONFLICT')
    db.executescript("""
        UPDATE dedup_ledger SET disposition=(
            SELECT reason FROM quarantined_groups q WHERE q.group_id=dedup_ledger.group_id)
          WHERE group_id IN (SELECT group_id FROM quarantined_groups);
        DROP INDEX ledger_group;
        CREATE INDEX ledger_sha ON dedup_ledger(sha);
        CREATE TEMP TABLE tensor_decision AS
          SELECT sha,min(id) AS representative,
            CASE WHEN count(DISTINCT y)>1 OR count(DISTINCT family)>1 THEN 'CONFLICTING_TENSOR_LABEL'
                 WHEN count(DISTINCT group_id)>1 THEN 'CROSS_GROUP_TENSOR'
                 ELSE 'WITHIN_GROUP_DUPLICATE' END AS reason
          FROM dedup_ledger GROUP BY sha HAVING count(*)>1;
        CREATE UNIQUE INDEX decision_key ON tensor_decision(sha);
        UPDATE dedup_ledger SET disposition=(SELECT reason FROM tensor_decision t WHERE t.sha=dedup_ledger.sha),
            representative_id=(SELECT CASE WHEN reason='WITHIN_GROUP_DUPLICATE' THEN representative END
                               FROM tensor_decision t WHERE t.sha=dedup_ledger.sha)
          WHERE disposition='RETAINED' AND sha IN (SELECT sha FROM tensor_decision)
            AND id NOT IN (SELECT representative FROM tensor_decision WHERE reason='WITHIN_GROUP_DUPLICATE');
        DROP INDEX ledger_sha;
        INSERT INTO samples(id,dataset,shard,row_no,sha,group_id,y,family,owner)
          SELECT id,dataset,shard,row_no,sha,group_id,y,family,owner
          FROM dedup_ledger WHERE disposition='RETAINED' ORDER BY id;
    """)
    dispositions=dict(db.execute('SELECT disposition,count(*) FROM dedup_ledger GROUP BY disposition'))
    by_source=[dict(zip(('capture_sha256','family','owner','disposition','samples'),row)) for row in db.execute(
        'SELECT capture,family,owner,disposition,count(*) FROM dedup_ledger '
        'GROUP BY capture,family,owner,disposition ORDER BY capture,family,owner,disposition')]
    excluded_patterns=db.execute("SELECT count(*) FROM tensor_decision WHERE reason!='WITHIN_GROUP_DUPLICATE'").fetchone()[0]
    mixed=db.execute("SELECT count(*) FROM quarantined_groups WHERE reason='MIXED_BINARY_GROUP'").fetchone()[0]
    groups=db.execute("SELECT sum(removed),sum(removed AND NOT retained) FROM "
        "(SELECT max(disposition!='RETAINED') removed,max(disposition='RETAINED') retained "
        "FROM dedup_ledger GROUP BY group_id)").fetchone()

    return excluded_patterns,mixed,dict(policy='PRE_REDUCTION_FAMILY_PURITY_EXACT_SHA_V1',
        table='dedup_ledger',dispositions=dispositions,by_source=by_source,
        groups_with_exclusions=groups[0],fully_excluded_groups=groups[1])


def build_catalog(inputs,workspace,output,*,seed=42,progress=None,pilot_dedup=False):
    """Verify source shard inventories and build a catalog with connection-group split and client assignments."""
    require(type(seed) is int and 0<=seed<2**31-1,'CATALOG_SEED')
    require(1<=len(inputs)<=24,'ONE_TO_24_INPUT_DATASETS')
    declared=[]

    for directory,owner in inputs:
        require(owner is None or type(owner) is int and owner in (0,1),'INPUT_OWNER')
        path=regular_file(Path(directory)/'manifest.json')
        declared.append((file_sha256(path),Path(directory).absolute(),owner))
    require(len({d[0] for d in declared})==len(declared),'DUPLICATE_INPUT_DATASET')
    output,budget=new_output(output,workspace)
    db=None
    previous=None

    try:
        db=sqlite3.connect(output/'catalog.sqlite')
        # Register priority UDF on scalar group_id values to avoid a row-by-row Python update pass.
        db.create_function('nids_priority',1,lambda group:hashlib.sha256((str(seed)+':'+group).encode()).hexdigest())
        db.executescript('PRAGMA page_size=4096; PRAGMA max_page_count=393216; PRAGMA cache_size=-16384; '
            'PRAGMA journal_mode=DELETE; PRAGMA temp_store=FILE; '
            'CREATE TABLE samples(id INTEGER PRIMARY KEY,dataset TEXT,shard INTEGER,row_no INTEGER,sha TEXT,'
            'group_id TEXT,y INTEGER,family TEXT,owner INTEGER,eligible INTEGER DEFAULT 1,split TEXT,client INTEGER); '
            'CREATE TABLE group_seen(group_id TEXT,y INTEGER,owner INTEGER,PRIMARY KEY(group_id,y,owner)) WITHOUT ROWID;')
        if pilot_dedup:
            db.execute("CREATE TABLE dedup_ledger(id INTEGER PRIMARY KEY,dataset TEXT,shard INTEGER,row_no INTEGER,"
                       "sha TEXT,group_id TEXT,y INTEGER,family TEXT,owner INTEGER,capture TEXT,"
                       "disposition TEXT NOT NULL DEFAULT 'RETAINED',representative_id INTEGER)")
        previous=db.execute('PRAGMA temp_store_directory').fetchone()
        db.execute('PRAGMA temp_store_directory='+db.execute('SELECT quote(?)',(str(output),)).fetchone()[0])
        db.set_progress_handler(budget.sqlite_progress,20000)
        capture_counts=Counter(s['context']['capture_sha256']
            for _,directory,_ in declared for s in read_manifest(directory).get('sources',[]))
        sources=[]
        total=0
        hot_shas=OrderedDict()
        all_families=set()
        for dataset_id,directory,owner in sorted(declared,key=lambda item:item[0]):
            reader=FlowShardReader(directory)
            m=reader.manifest
            require(canonical_bytes(m['feature_configuration'])==canonical_bytes(configuration(input_kind='decoded_pcap')),
                    'FEATURE_CONFIGURATION_MISMATCH')
            captures={s['context']['capture_sha256'] for s in m['sources']}
            need_group_audit=len(m['label_counts'])>1 or any(capture_counts[c]>1 for c in captures)
            seen_owner=-1 if owner is None else owner
            require(sum(len(s['shards']) for s in sources)+len(m['shards'])<=2048,'GLOBAL_SHARD_COUNT_CAP')
            shard=0
            row=0
            counts=Counter()
            families_observed=Counter()
            for batch in reader.batches(256,metadata=True):
                for i,y in enumerate(batch['y']):
                    meta=json.loads(batch['metadata'][i].tobytes())
                    group=batch['group_id'][i].decode()
                    sha=batch['tensor_sha256'][i].decode()
                    family=batch['attack_type'][i].decode()
                    y=int(y)
                    require(HEX.fullmatch(group) and HEX.fullmatch(sha),'SAMPLE_HASH_ENCODING')
                    core=meta['core']
                    capture=core['capture']['capture_sha256']
                    require(capture in captures and core['full_window_complete'] is True
                            and type(meta['y']) is int and meta['y']==y,'UNVERIFIED_SAMPLE_LINEAGE')
                    expected=hashlib.sha256((capture+canonical_bytes(core['flow_tuple']).decode()).encode()).hexdigest()
                    require(group==expected,'CONNECTION_GROUP_IDENTITY')
                    require((y==0 and family=='Normal') or (y==1 and family in (*ATTACK_TYPES,'MULTI_ATTACK')),'NIDS_LABEL_FAMILY')
                    if family=='MULTI_ATTACK':
                        require(type(meta['attack_types']) is list and 2<=len(meta['attack_types'])<=14
                                and all(v in ATTACK_TYPES for v in meta['attack_types']),'MULTI_ATTACK_LINEAGE')
                    counts[str(y)]+=1
                    families_observed[family]+=1
                    all_families.add(family)
                    total+=1
                    require(total<=8000000,'CATALOG_SAMPLE_CAP')
                    if pilot_dedup:
                        db.execute('INSERT INTO dedup_ledger(id,dataset,shard,row_no,sha,group_id,y,family,owner,capture) '
                                   'VALUES(?,?,?,?,?,?,?,?,?,?)',
                                   (total,dataset_id,shard,row,sha,group,y,family,owner,capture))
                    else:
                        if need_group_audit:
                            db.execute('INSERT OR IGNORE INTO group_seen(group_id,y,owner) VALUES(?,?,?)',
                                       (group,y,seen_owner))
                        # Bound RAM with a 32k LRU cache while still writing at least one conflict witness to SQLite.
                        state=hot_shas.get(sha)
                        insert_row=True
                        if state is not None:
                            hot_shas.move_to_end(sha)
                            if state[2] or (group==state[0] and y==state[1]):
                                insert_row=False
                            else:
                                state[2]=True
                        else:
                            if len(hot_shas)>=32768:
                                hot_shas.popitem(last=False)
                            hot_shas[sha]=[group,y,False]
                        if insert_row:
                            db.execute('INSERT INTO samples(id,dataset,shard,row_no,sha,group_id,y,family,owner) VALUES(?,?,?,?,?,?,?,?,?)',
                                       (total,dataset_id,shard,row,sha,group,y,family,owner))
                    row+=1
                    if row==m['shards'][shard]['samples']:
                        shard+=1
                        row=0
                    if total%4096==0:
                        db.commit()
                        budget.check()
                        if progress:
                            progress('catalog_ingest',total)
            db.commit()
            budget.check()
            require(dict(counts)==m['label_counts'] and shard==len(m['shards']) and row==0,'INPUT_OBSERVED_COUNTS')
            require(dict(families_observed)==m['attack_type_counts'],'INPUT_FAMILY_COUNTS')
            require(file_sha256(directory/'manifest.json')==dataset_id,'INPUT_MANIFEST_CHANGED')
            try:
                hint=directory.relative_to(Path(workspace).resolve()).as_posix()
            except ValueError:
                hint=str(directory)
            sources.append(dict(dataset_id=dataset_id,owner=owner,path_hint=hint,shards=m['shards']))
        hot_shas.clear()
        deduplication=None
        if pilot_dedup:
            excluded_patterns,excluded_mixed,deduplication=_pilot_deduplicate(db)
            db.commit()
            db.execute('DROP TABLE group_seen')
            db.commit()
        else:
            db.execute('CREATE INDEX by_sha ON samples(sha)')
            excluded_patterns=db.execute('SELECT count(*) FROM (SELECT 1 FROM samples INDEXED BY by_sha '
                'GROUP BY sha HAVING count(DISTINCT group_id)>1 OR count(DISTINCT y)>1)').fetchone()[0]
            db.execute('DELETE FROM samples WHERE id NOT IN (SELECT min(id) FROM samples INDEXED BY by_sha '
                'GROUP BY sha HAVING count(DISTINCT group_id)=1 AND count(DISTINCT y)=1)')
            db.commit()
            db.execute('DROP INDEX by_sha')
            db.commit()
            require(not db.execute('SELECT 1 FROM group_seen GROUP BY group_id HAVING count(DISTINCT owner)>1 LIMIT 1').fetchone(),
                    'GROUP_OWNER_CONFLICT')
            excluded_mixed=db.execute('SELECT count(*) FROM (SELECT 1 FROM group_seen GROUP BY group_id '
                'HAVING count(DISTINCT y)>1)').fetchone()[0]
            if excluded_mixed:
                db.execute('DELETE FROM samples WHERE group_id IN (SELECT group_id FROM group_seen '
                    'GROUP BY group_id HAVING count(DISTINCT y)>1)')
            db.commit()
            db.execute('DROP TABLE group_seen')
            db.commit()
        distinct_families=sorted(all_families)
        db.executescript('CREATE TABLE groups AS SELECT group_id,min(y) y,min(owner) owner,count(*) n,'
            'nids_priority(group_id) priority,NULL split,NULL client FROM samples WHERE eligible=1 GROUP BY group_id; '
            'CREATE UNIQUE INDEX group_key ON groups(group_id);')
        db.commit()
        assigned=Counter()
        for owner in (0,1,None):
            for y in (0,1):
                count=db.execute('SELECT count(*) FROM groups WHERE y=? AND owner IS ?',(y,owner)).fetchone()[0]
                if count==0:
                    continue
                require(count>=(4 if owner is None else 3),'INSUFFICIENT_CONNECTION_GROUPS:'+str(y)+':'+str(owner))
                hold=max(1,count*15//100)
                train=count-2*hold
                batch_updates=[]
                for number,(group,n) in enumerate(db.execute('SELECT group_id,n FROM groups WHERE y=? AND owner IS ? '
                    'ORDER BY priority,group_id',(y,owner))):
                    split='train' if number<train else 'validation' if number<train+hold else 'test'
                    client=None
                    if split=='train':
                        client=owner if owner is not None else min((0,1),key=lambda c:(assigned[c,y],c))
                        assigned[client,y]+=n
                    batch_updates.append((split,client,group))
                    if len(batch_updates)==2048:
                        db.executemany('UPDATE groups SET split=?,client=? WHERE group_id=?',batch_updates)
                        batch_updates=[]
                if batch_updates:
                    db.executemany('UPDATE groups SET split=?,client=? WHERE group_id=?',batch_updates)
        group_count=db.execute('SELECT count(*) FROM groups').fetchone()[0]
        db.execute('UPDATE samples SET split=(SELECT split FROM groups WHERE groups.group_id=samples.group_id),'
                   'client=(SELECT client FROM groups WHERE groups.group_id=samples.group_id) WHERE eligible=1')
        db.commit()
        db.execute('DROP TABLE groups')
        db.commit()
        db.executescript('CREATE INDEX by_sha ON samples(eligible,sha); '
            'CREATE INDEX by_group ON samples(eligible,group_id,split,client); '
            'CREATE INDEX selection ON samples(eligible,split,client,sha); '
            'CREATE UNIQUE INDEX location ON samples(dataset,shard,row_no);')
        db.commit()
        audit(db)
        require(db.execute('PRAGMA quick_check').fetchall()==[('ok',)],'SQLITE_INTEGRITY_CHECK')
        budget.check(force=True)
        counts={s:class_counts(db,s) for s in SPLITS}
        clients={str(c):{s:class_counts(db,s,c) for s in SPLITS} for c in (0,1)}
        families=[dict(split=s,family=f,samples=n) for s,f,n in db.execute(
            'SELECT split,family,count(*) FROM samples WHERE eligible=1 GROUP BY split,family ORDER BY split,family')]
        family_coverage={f:{s:0 for s in SPLITS} for f in distinct_families}
        for row in families:
            family_coverage[row['family']][row['split']]=row['samples']
        stats=dict(input_samples=total,retained_samples=db.execute('SELECT count(*) FROM samples WHERE eligible=1').fetchone()[0],
            excluded_cross_group_or_conflicting_tensor_patterns=excluded_patterns,
            excluded_mixed_label_groups=excluded_mixed,groups=group_count)
        stats['excluded_samples']=total-stats['retained_samples']
        db.set_progress_handler(None,0)
        db.execute('PRAGMA temp_store_directory='+db.execute('SELECT quote(?)',(previous[0] if previous else '',)).fetchone()[0])
        db.close()
        db=None
        index=output/'catalog.sqlite'
        result=dict(format=FORMAT,status='COMPLETE_CONNECTION_CATALOG',seed=seed,sources=sources,
            index=dict(filename=index.name,bytes=index.stat().st_size,sha256=file_sha256(index)),statistics=stats,
            split_counts=counts,client_counts=clients,attack_type_counts=families,family_coverage=family_coverage,
            label_provenance=PROVENANCE,independent_ground_truth_verified=False,training_ready=True,
            policy='EXCLUDE_CROSS_GROUP_OR_LABEL_DUPLICATES; KEEP_ONE_WITHIN_GROUP; GROUP_HOLDOUT_70_15_15',
            scope='WITHIN_CAPTURE_CONNECTION_HOLDOUT; not unseen-capture/attack generalization',
            owner_contract='0/1=local; null=shared available on both; validation/test shared rows must not be counted twice',
            native_ARM64='NOT VERIFIED',training=False)
        if deduplication is not None:
            require(sum(deduplication['dispositions'].values())==total and
                    deduplication['dispositions'].get('RETAINED',0)==stats['retained_samples'],'DEDUP_LEDGER_ACCOUNTING')
            result['deduplication']=deduplication
        result['catalog_id']=identity(result)
        _new_json(output/'manifest.json',result)
        return result
    except Exception as error:
        _new_json(output/'FAILED.json',dict(status='FAILED_RETAINED',error=str(error),automatic_cleanup=False))
        raise
    finally:
        if db is not None:
            try:
                db.execute('PRAGMA temp_store_directory='+db.execute('SELECT quote(?)',(previous[0] if previous else '',)).fetchone()[0])
            finally:
                db.close()


PAIR_FORMAT='nids-ddos-partition-pair/1.0.0'
MEMBER_FORMAT='nids-ddos-connection-catalog/1.0.0'
PAIR_STATUS='COMPLETE_DDOS_PARTITION_PAIR'
MEMBER_STATUS='COMPLETE_DDOS_CONNECTION_CATALOG'
PAIR_POLICY='ddos-pair/v1'
FAMILIES=('DDoS_HTTP','DDoS_ICMP','DDoS_TCP','DDoS_UDP')
MODES=('iid','non-iid')
CORPUS_COLUMNS='id,dataset,shard,row_no,sha,group_id,y,family,owner,split'
SAMPLE_TABLE=('CREATE TABLE samples(id INTEGER PRIMARY KEY,dataset TEXT,shard INTEGER,row_no INTEGER,sha TEXT,'
              'group_id TEXT,y INTEGER,family TEXT,owner INTEGER,eligible INTEGER,split TEXT,client INTEGER)')
MEMBER_INDEXES=('CREATE INDEX by_sha ON samples(eligible,sha); '
                'CREATE INDEX by_group ON samples(eligible,group_id,split,client); '
                'CREATE INDEX selection ON samples(eligible,split,client,sha); '
                'CREATE UNIQUE INDEX location ON samples(dataset,shard,row_no);')


def _fingerprint(value):
    return 'sha256:'+hashlib.sha256(canonical_bytes(value)).hexdigest()


def _rows_digest(rows):
    digest=hashlib.sha256()
    for row in rows:
        digest.update(canonical_bytes(list(row))+b'\n')
    return digest.hexdigest()


def _pair_parameters(families,seed):
    require(type(seed) is int and 0<=seed<2**31-1,'CATALOG_SEED')
    require(type(families) in (tuple,list) and len(families)==2 and all(f in FAMILIES for f in families)
            and families[0]!=families[1],'TWO_DISTINCT_DDOS_FAMILIES_REQUIRED')
    return sorted(families)


def _targets(families,mode):
    return {'Normal':50,**dict(zip(families,(50,50) if mode=='iid' else (80,20)))}


def _constraint(mode,family,reason,**details):
    raise ValueError(f'DDOS_PARTITION_CONSTRAINT:{mode}:{family}:{reason}:'
                     +json.dumps(details,sort_keys=True))


def _assignments(db,families,mode,seed):
    """Choose one owner per training group according to the selected distribution and fixed-owner constraints."""
    db.create_function('pair_priority',2,lambda family,group:
        hashlib.sha256(f'{PAIR_POLICY}:{seed}:{family}:{group}'.encode()).digest())
    for family,target in _targets(families,mode).items():
        counts={owner:(groups,samples) for owner,groups,samples in db.execute(
            "SELECT owner,count(DISTINCT group_id),count(*) FROM samples WHERE split='train' AND family=? GROUP BY owner",
            (family,))}
        groups=sum(n for n,_ in counts.values())
        samples=sum(n for _,n in counts.values())
        if groups<2:
            _constraint(mode,family,'MIN_GROUPS',groups=groups,samples=samples)
        quota0=min(groups-1,max(1,(target*groups+50)//100))
        quota=(quota0,groups-quota0)
        remaining=[quota[c]-counts.get(c,(0,0))[0] for c in (0,1)]
        assigned=[counts.get(c,(0,0))[1] for c in (0,1)]
        if min(remaining)<0:
            _constraint(mode,family,'OWNER_QUOTA',quota=quota,
                        fixed_groups=[counts.get(c,(0,0))[0] for c in (0,1)],
                        fixed_samples=assigned)
        targets=(target,100-target)
        for group,owner,n,observed in db.execute(
                "SELECT group_id,owner,count(*) n,min(client) FROM samples WHERE split='train' AND family=? "
                "GROUP BY group_id,owner ORDER BY n DESC,pair_priority(?,group_id),group_id",(family,family)):
            if owner is None:
                client=max((c for c in (0,1) if remaining[c]>0),
                           key=lambda c:(targets[c]*samples-100*assigned[c],-c))
                assigned[client]+=n
                remaining[client]-=1
            else:
                client=owner
            yield group,client,observed
        if not (target-10)*samples<=100*assigned[0]<=(target+10)*samples:
            _constraint(mode,family,'SAMPLE_SHARE',target_percent=target,bounds=[target-10,target+10],
                        client_samples=assigned,group_quota=quota)


def _overlap(db):
    """Compute the overlap diagnostics used to catch split and owner leakage."""
    pairs=(('train-client-0',"split='train' AND client=0",'train-client-1',"split='train' AND client=1"),
           ('train',"split='train'",'validation',"split='validation'"),
           ('train',"split='train'",'test',"split='test'"),
           ('validation',"split='validation'",'test',"split='test'"))
    result={}

    for left,a,right,b in pairs:
        result[f'{left}/{right}']={}
        for key in ('id','sha','group_id'):
            sql=(f'SELECT {key} FROM samples WHERE {a} INTERSECT SELECT {key} FROM samples WHERE {b}')
            count=db.execute(f'SELECT count(*) FROM ({sql})').fetchone()[0]
            result[f'{left}/{right}'][key]=count
            if count:
                examples=[row[0] for row in db.execute(f'SELECT * FROM ({sql}) LIMIT 5')]
                raise ValueError(f'DDOS_PARTITION_OVERLAP:{left}/{right}:{key}:{count}:{examples}')

    return result


def audit_partition_member(db,descriptor,mode,sources):
    """Verify a member's eligible groups, family counts, source bindings, and overlap constraints."""
    families=_pair_parameters(descriptor['attack_families'],descriptor['seed'])
    require(mode in MODES and descriptor['policy']==PAIR_POLICY,'DDOS_PARTITION_POLICY')
    allowed=('Normal',*families)
    db.create_function('valid_sha',1,lambda v:int(type(v) is str and HEX.fullmatch(v) is not None))
    require(db.execute(
        "SELECT id FROM samples WHERE typeof(id)!='integer' OR id<1 OR eligible IS NOT 1 "
        "OR valid_sha(sha)!=1 OR valid_sha(group_id)!=1 OR valid_sha(dataset)!=1 "
        "OR typeof(shard)!='integer' OR shard<0 OR typeof(row_no)!='integer' OR row_no<0 "
        "OR typeof(y)!='integer' OR y NOT IN (0,1) OR family IS NULL OR family NOT IN (?,?,?) "
        "OR (family='Normal')!=(y=0) OR (owner IS NOT NULL AND owner NOT IN (0,1)) LIMIT 1",allowed
    ).fetchone() is None,'DDOS_INVALID_INDEX_ROW')
    require(db.execute("SELECT 1 FROM samples GROUP BY group_id "
        "HAVING count(DISTINCT coalesce(owner,-1))!=1 OR count(DISTINCT family)!=1 LIMIT 1").fetchone() is None,
        'DDOS_INVALID_GROUP_OWNER_OR_FAMILY')

    for dataset,owner,shard,max_row in db.execute(
            'SELECT dataset,owner,shard,max(row_no) FROM samples GROUP BY dataset,owner,shard'):
        require(dataset in sources and sources[dataset]['owner']==owner and
                shard<len(sources[dataset]['shards']) and max_row<sources[dataset]['shards'][shard]['samples'],
                'DDOS_SOURCE_LOCATION_OR_OWNER')

    overlap=_overlap(db)
    audit(db)
    require(db.execute('SELECT 1 FROM samples GROUP BY id HAVING count(*)!=1 LIMIT 1').fetchone() is None and
            db.execute('SELECT 1 FROM samples GROUP BY dataset,shard,row_no HAVING count(*)!=1 LIMIT 1').fetchone() is None,
            'DDOS_DUPLICATE_ID_OR_LOCATION')
    require(not db.execute('SELECT s.id FROM samples s LEFT JOIN lineage l ON s.id=l.id '
        "WHERE l.id IS NULL OR valid_sha(l.capture)!=1 OR typeof(l.first_ns)!='integer' "
        "OR typeof(l.last_ns)!='integer' OR l.first_ns>l.last_ns LIMIT 1").fetchone() and
        not db.execute('SELECT l.id FROM lineage l LEFT JOIN samples s ON s.id=l.id WHERE s.id IS NULL LIMIT 1').fetchone()
        and not db.execute('SELECT s.group_id FROM lineage l JOIN samples s ON s.id=l.id '
                           'GROUP BY s.group_id HAVING count(DISTINCT l.capture)!=1 LIMIT 1').fetchone(),
        'DDOS_CAPTURE_LINEAGE_MISMATCH')

    for split in SPLITS:
        for family in allowed:
            if not db.execute('SELECT 1 FROM samples WHERE split=? AND family=? LIMIT 1',(split,family)).fetchone():
                _constraint(mode,family,'MISSING_FOLD_SUPPORT',split=split)
    for group,expected,actual in _assignments(db,families,mode,descriptor['seed']):
        require(actual==expected,f'DDOS_ASSIGNMENT_REPLAY_MISMATCH:{group}')

    counts=[dict(zip(('split','client','y','family','owner','dataset','samples','groups'),row)) for row in db.execute(
        'SELECT split,client,y,family,owner,dataset,count(*),count(DISTINCT group_id) FROM samples '
        'GROUP BY split,client,y,family,owner,dataset ORDER BY split,client,y,family,owner,dataset')]
    captures=[dict(zip(('split','client','dataset','capture','samples','groups','first_ns','last_ns'),row))
              for row in db.execute('SELECT split,client,dataset,capture,count(*),count(DISTINCT group_id),'
                  'min(first_ns),max(last_ns) FROM samples s JOIN lineage l ON s.id=l.id '
                  'GROUP BY split,client,dataset,capture ORDER BY split,client,dataset,capture')]
    strata=[]

    for family,target in _targets(families,mode).items():
        clients=[{'samples':0,'groups':0},{'samples':0,'groups':0}]
        for c,n,g in db.execute("SELECT client,count(*),count(DISTINCT group_id) FROM samples "
                                "WHERE split='train' AND family=? GROUP BY client",(family,)):
            clients[c]=dict(samples=n,groups=g)
        total=sum(c['samples'] for c in clients)
        strata.append(dict(family=family,target_client0_percent=target,clients=clients,
                           deviation_percentage_points=100*clients[0]['samples']/total-target))
    if 'cohort' in descriptor:
        cohort=descriptor['cohort']
        n=cohort['train_samples_per_family']
        require(cohort==dict(policy='pilot-cohort/v1',train_samples_per_family=n,owner='shared',
                             whole_group='one_retained_sample') and type(n) is int and n>=10 and n%10==0
                and 3*n//2<=4096 and all(v['owner'] is None for v in sources.values()),'PILOT_COHORT_POLICY')
        for stratum in strata:
            target=n*stratum['target_client0_percent']//100
            require(stratum['clients']==[dict(samples=k,groups=k) for k in (target,n-target)],
                    'PILOT_COHORT_EXACT_ALLOCATION')
    corpus={s:_rows_digest(db.execute(f'SELECT {CORPUS_COLUMNS} FROM samples WHERE split=? ORDER BY id',(s,)))
            for s in SPLITS}
    corpus['all']=_rows_digest(db.execute(f'SELECT {CORPUS_COLUMNS} FROM samples ORDER BY id'))

    return dict(overlap=overlap,counts=counts,captures=captures,strata=strata,corpus=corpus,
                lineage_sha256=_rows_digest(db.execute('SELECT id,capture,first_ns,last_ns FROM lineage ORDER BY id')),
                train_assignment_sha256=_rows_digest(db.execute("SELECT id,client FROM samples WHERE split='train' ORDER BY id")))


def _comparison(iid,non_iid):
    """Summarize the differences between IID and Non-IID members without changing either selection."""
    require(iid['corpus']==non_iid['corpus'] and iid['lineage_sha256']==non_iid['lineage_sha256'],
            'DDOS_CORPUS_OR_HOLDOUT_MISMATCH')
    def totals(a,c):
        rows=[row for row in a['counts'] if row['split']=='train']
        return (sum(row['samples'] for row in rows if row['client']==c),
                sum(row['samples'] for row in rows if row['client']==c and row['y']==1),
                sum(row['samples'] for row in rows))
    for c in (0,1):
        n0,a0,t0=totals(iid,c)
        n1,a1,t1=totals(non_iid,c)
        if 100*abs(n0*t1-n1*t0)>5*t0*t1 or 100*abs(a0*n1-a1*n0)>5*n0*n1:
            _constraint('pair','all','QUANTITY_OR_BINARY_DRIFT',client=c,iid=[n0,a0,t0],non_iid=[n1,a1,t1])


def partition_member_identity(manifest):
    return _fingerprint({k:manifest[k] for k in (
        'format','mode','pair_id','descriptor','index','audit','split_counts','client_counts','statistics','sources')})


def _check_parent_lineage(parent,member_db,budget):
    """Verify that member rows and group ownership derive from the pinned parent catalog."""
    from nids_ml.pcap.decoder import file_signature
    with readonly(parent.index) as db:
        for dataset,source in parent.inputs.items():
            reader=parent.dataset(dataset)
            known={s['context']['capture_sha256'] for s in reader.manifest['sources']}
            require(canonical_bytes(reader.manifest['feature_configuration'])==
                    canonical_bytes(configuration(input_kind='decoded_pcap')),'FEATURE_CONFIGURATION_MISMATCH')
            cursor=iter(db.execute('SELECT shard,row_no,sha,group_id,y,family,owner,id FROM samples '
                                   'WHERE eligible=1 AND dataset=? ORDER BY shard,row_no',(dataset,)))
            item=next(cursor,None)
            shard=row=0
            for batch in reader.batches(128,metadata=True):
                for pos,data in enumerate(batch['metadata']):
                    if item is not None and item[:2]==(shard,row):
                        _,_,sha,group,y,family,owner,sample_id=item
                        meta=json.loads(data.tobytes())
                        core=meta['core']
                        capture=core['capture']['capture_sha256']
                        expected=hashlib.sha256((capture+canonical_bytes(core['flow_tuple']).decode()).encode()).hexdigest()
                        require(capture in known and expected==group and core['full_window_complete'] is True
                                and (sha,group,y,family,owner)==(meta['tensor_sha256'],meta['group_id'],meta['y'],
                                meta['attack_type'],source['owner']),'DDOS_PARENT_SAMPLE_LINEAGE')
                        require((type(y) is int and y==0 and family=='Normal') or
                                (type(y) is int and y==1 and family in (*ATTACK_TYPES,'MULTI_ATTACK')),
                                'DDOS_PARENT_LABEL_FAMILY')
                        first,last=core['first_timestamp_ns'],core['last_timestamp_ns']
                        require(type(first) is int and type(last) is int and first<=last,
                                'DDOS_PARENT_TIMESTAMP_LINEAGE')
                        member_db.execute('INSERT INTO lineage SELECT ?,?,?,? WHERE EXISTS '
                                          '(SELECT 1 FROM samples WHERE id=?)',(sample_id,capture,first,last,sample_id))
                        item=next(cursor,None)
                    row+=1
                    if row==reader.identities[shard][2]['samples']:
                        shard+=1
                        row=0
                budget.check()
            require(item is None,'DDOS_PARENT_LOCATION_MISSING')
        require(not db.execute("SELECT 1 FROM samples WHERE eligible=1 GROUP BY group_id "
                               "HAVING count(DISTINCT coalesce(owner,-1))!=1 OR count(DISTINCT y)!=1 LIMIT 1").fetchone(),
                'DDOS_PARENT_GROUP_OWNER_OR_LABEL')
        for (dataset,) in db.execute('SELECT DISTINCT dataset FROM samples WHERE eligible=1'):
            require(dataset in parent.inputs,'DDOS_PARENT_UNKNOWN_SOURCE')
    require(file_signature(parent.index)==parent.signature and
            file_sha256(parent.index)==parent.manifest['index']['sha256'],'DDOS_PARENT_INDEX_CHANGED')


def _member_db(path):
    db=sqlite3.connect(path)
    db.executescript('PRAGMA page_size=4096; PRAGMA max_page_count=393216; '
                     'PRAGMA cache_size=-8192; PRAGMA journal_mode=DELETE; PRAGMA temp_store=FILE;')
    return db


def _select_cohort(parent,db,families,*,pilot_size=None):
    """Choose the eligible shared cohort before deriving separate client assignments."""
    db.execute(SAMPLE_TABLE)
    db.execute('CREATE TABLE lineage(id INTEGER PRIMARY KEY,capture TEXT,first_ns INTEGER,last_ns INTEGER)')
    allow=('Normal',*families)
    with readonly(parent.index) as source:
        group_query=("WITH selection AS (SELECT group_id,count(*) n,CASE "
            "WHEN max(family='MULTI_ATTACK') THEN 'MULTI_ATTACK' "
            "WHEN count(DISTINCT family)>1 THEN 'MIXED_FAMILY' "
            "WHEN min(family) NOT IN (?,?,?) THEN 'OUTSIDE_FAMILY_ALLOWLIST' END reason "
            "FROM samples WHERE eligible=1 GROUP BY group_id) ")
        exclusions={reason:dict(groups=groups,samples=samples) for reason,groups,samples in source.execute(
            group_query+'SELECT reason,count(*),sum(n) FROM selection WHERE reason IS NOT NULL GROUP BY reason',allow)}
        rows=source.execute(group_query+f'SELECT {CORPUS_COLUMNS},1,NULL FROM samples JOIN '
            '(SELECT group_id AS selected_group FROM selection WHERE reason IS NULL) ON group_id=selected_group '
            'WHERE eligible=1 ORDER BY id',allow)
        omitted=0
        if pilot_size is not None:
            require(not exclusions,'PILOT_CANNOT_CHANGE_FROZEN_FOLDS')
            source.create_function('pilot_priority',1,lambda group:hashlib.sha256(
                f'pilot-cohort/v1:{parent.manifest["seed"]}:{group}'.encode()).digest())
            chosen=set()
            for family in allow:
                ids=[i for (i,) in source.execute(
                    "SELECT min(id) FROM samples WHERE eligible=1 AND split='train' AND family=? "
                    "GROUP BY group_id HAVING count(*)=1 AND count(owner)=0 "
                    "ORDER BY pilot_priority(group_id),group_id LIMIT ?",(family,pilot_size))]
                require(len(ids)==pilot_size,f'PILOT_COHORT_INFEASIBLE:{family}:{len(ids)}/{pilot_size}')
                chosen.update(ids)
            omitted=sum(class_counts(source,'train').values())-len(chosen)
            holdout=source.execute(f"SELECT {CORPUS_COLUMNS},1,NULL FROM samples "
                                   "WHERE eligible=1 AND split!='train' ORDER BY id")
            db.executemany(f'INSERT INTO samples({CORPUS_COLUMNS},eligible,client) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',holdout)
            train_row=f"SELECT {CORPUS_COLUMNS},1,NULL FROM samples WHERE eligible=1 AND split='train' AND id=?"
            db.executemany(f'INSERT INTO samples({CORPUS_COLUMNS},eligible,client) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                           (source.execute(train_row,(i,)).fetchone() for i in sorted(chosen)))
        else:
            db.executemany(f'INSERT INTO samples({CORPUS_COLUMNS},eligible,client) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',rows)
        count=db.execute('SELECT count(*) FROM samples').fetchone()[0]
        require(count+omitted+sum(r['samples'] for r in exclusions.values())==
                parent.manifest['statistics']['retained_samples'],'DDOS_COHORT_ACCOUNTING')

    db.executescript(MEMBER_INDEXES)
    return exclusions


def build_ddos_partition_pair(parent_catalog,workspace,output,*,attack_families,seed=42,progress=None,train_samples_per_family=None):
    """Build matched IID and Non-IID members from one verified parent and one admitted cohort."""
    from contextlib import closing
    from nids_ml.storage.partitioned import PartitionReader
    families=_pair_parameters(attack_families,seed)
    parent=PartitionReader(parent_catalog,workspace)
    require(parent.manifest['format']==FORMAT,'DDOS_MAPPED_V1_PARENT_REQUIRED')
    if train_samples_per_family is not None:
        n=train_samples_per_family
        require(type(n) is int and n>=10 and n%10==0 and 3*n//2<=4096,'PILOT_COHORT_CAP_OR_QUOTA')
        require(seed==parent.manifest['seed'],'PILOT_FROZEN_SEED_MISMATCH')
        require(all(v['owner'] is None for v in parent.inputs.values()),'PILOT_COHORT_SHARED_OWNER_REQUIRED')
    destination=Path(output).resolve()
    source_dirs=[(parent.workspace/Path(source['path_hint'])).resolve() for source in parent.inputs.values()]
    require(not any(destination.is_relative_to(path) for path in [parent.directory.resolve(),*source_dirs]),
            'DDOS_OUTPUT_INSIDE_PARENT_ARTIFACT')
    parent_manifest=parent.directory/'manifest.json'
    parent_pin=dict(catalog_id=parent.manifest['catalog_id'],manifest_sha256=file_sha256(parent_manifest),
                    index_sha256=parent.manifest['index']['sha256'])
    output,budget=new_output(output,workspace)
    descriptor=dict(policy=PAIR_POLICY,seed=seed,attack_families=families,parent=parent_pin,
                    evaluation_placement='shared_to_client_0;local_to_owner')
    if train_samples_per_family is not None:
        descriptor['cohort']=dict(policy='pilot-cohort/v1',train_samples_per_family=train_samples_per_family,
                                  owner='shared',whole_group='one_retained_sample')
    summaries={}
    members={}

    try:
        for mode in MODES:
            (output/mode).mkdir()
        with closing(_member_db(output/'iid/catalog.sqlite')) as iid:
            iid.set_progress_handler(budget.sqlite_progress,20000)
            descriptor['exclusions']=_select_cohort(parent,iid,families,pilot_size=train_samples_per_family)
            _check_parent_lineage(parent,iid,budget)
            iid.commit()
            with closing(_member_db(output/'non-iid/catalog.sqlite')) as non_iid:
                iid.backup(non_iid)
        for mode in MODES:
            index=output/mode/'catalog.sqlite'
            with closing(_member_db(index)) as db:
                db.set_progress_handler(budget.sqlite_progress,20000)
                db.execute('CREATE TEMP TABLE assignment(group_id TEXT PRIMARY KEY,client INTEGER) WITHOUT ROWID')
                db.executemany('INSERT INTO assignment VALUES(?,?)',
                    ((g,c) for g,c,_ in _assignments(db,families,mode,seed)))
                db.execute("UPDATE samples SET client=(SELECT client FROM assignment WHERE assignment.group_id=samples.group_id) "
                           "WHERE eligible=1 AND split='train'")
                db.commit()
                summaries[mode]=audit_partition_member(db,descriptor,mode,parent.inputs)
                require(db.execute('PRAGMA quick_check').fetchall()==[('ok',)],'SQLITE_INTEGRITY_CHECK')
                counts={s:class_counts(db,s) for s in SPLITS}
                clients={str(c):{s:class_counts(db,s,c) for s in SPLITS} for c in (0,1)}
                members[mode]=dict(format=MEMBER_FORMAT,status=MEMBER_STATUS,mode=mode,seed=seed,
                    sources=parent.manifest['sources'],split_counts=counts,client_counts=clients,
                    statistics=dict(retained_samples=sum(sum(v.values()) for v in counts.values())),
                    training_ready=True,label_provenance=PROVENANCE,independent_ground_truth_verified=False,
                    scope='WITHIN_CAPTURE_CONNECTION_HOLDOUT',audit=summaries[mode])
            members[mode]['index']=dict(filename=index.name,bytes=index.stat().st_size,sha256=file_sha256(index))
            budget.check(force=True)
            if progress:
                progress('partition_'+mode,members[mode]['statistics']['retained_samples'])
        _comparison(summaries['iid'],summaries['non-iid'])
        require(file_sha256(parent_manifest)==parent_pin['manifest_sha256'] and
                file_sha256(parent.index)==parent_pin['index_sha256'],'DDOS_PARENT_CHANGED')
        descriptor.update(corpus=summaries['iid']['corpus'],lineage_sha256=summaries['iid']['lineage_sha256'],
                          assignments={mode:summaries[mode]['train_assignment_sha256'] for mode in MODES})
        pair_id=_fingerprint(descriptor)
        pins={}
        for mode,member in members.items():
            member.update(pair_id=pair_id,descriptor=descriptor)
            member['catalog_id']=partition_member_identity(member)
            path=output/mode/'manifest.json'
            _new_json(path,member)
            require(read_manifest(path.parent)==member,'DDOS_MEMBER_MANIFEST_READBACK')
            pins[mode]=dict(catalog_id=member['catalog_id'],manifest_sha256=file_sha256(path),
                            index_sha256=member['index']['sha256'],strata=member['audit']['strata'])
        root=dict(format=PAIR_FORMAT,status=PAIR_STATUS,pair_id=pair_id,descriptor=descriptor,members=pins,
                  sources=parent.manifest['sources'],training=False)
        # Publish the root only after both members have been closed, audited and sealed.
        staged=output/'manifest.pending'
        _new_json(staged,root)
        require(staged.stat().st_size<=1048576,'MANIFEST_BYTE_CAP')
        budget.check(force=True)
        staged.rename(output/'manifest.json')
        return root
    except Exception as error:
        _new_json(output/'FAILED.json',dict(status='FAILED_RETAINED',error=str(error),automatic_cleanup=False))
        raise
