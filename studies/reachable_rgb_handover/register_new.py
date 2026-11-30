from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import random
import secrets
import sys

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/'learned_view_evidence'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SOURCES=('PROTOCOL.md','evaluate_routes.py','acquisition.py','register_new.py','observer.joblib',
  '../learned_view_evidence/acquire.py','../learned_view_evidence/model.py','../learned_view_evidence/views.py',
  '../mobile_view_risk/source.py','../mobile_view_risk/reference.py','../mobile_view_risk/vision.py',
  '../learned_view_evidence/registry.json')
def sums():return {name:sha(HERE/name) for name in SOURCES}
def verify():
    frozen=json.loads((HERE/'freeze.json').read_bytes())
    assert frozen['sources']==sums() and frozen['registry_sha256']==sha(HERE/'registry.json')
def register():
    old=json.loads((ORIGINAL/'registry.json').read_bytes())
    meta=Path('/tmp/semantic-arkit-metadata.csv')
    assert sha(meta)==old['metadata_sha256']
    records=list(csv.DictReader(meta.open()))
    buckets={}
    for v in records:
        if v['fold']=='Training':buckets.setdefault(v['visit_id'],[]).append(v)
    pool=[]
    for v in old['calibration']+old['test']:
        items=sorted(buckets[v['visit_id']],key=lambda a:int(a['video_id']))
        assert items[0]['video_id']==v['video_id']
        if len(items)>1:pool.append(items[1])
    assert len(pool)==len({v['visit_id']for v in pool})==757
    for v in pool:
        vid=v['video_id']
        for base in ('/tmp/semantic-arkit-frames','/tmp/semantic-learned-view-frames','/tmp/semantic-reachable-rgb-frames'):
            assert not(Path(base)/vid).exists()
    entropy=secrets.randbits(160);rng=random.Random(entropy)
    ordered=sorted(pool,key=lambda v:int(v['visit_id']));rng.shuffle(ordered)
    reg={'entropy':str(entropy),'calibration':ordered[:378],'test':ordered[378:]}
    with (HERE/'registry.json').open('x') as f:json.dump(reg,f,indent=2);f.write('\n')
    with (HERE/'freeze.json').open('x') as f:
        json.dump(dict(time_utc=datetime.now(timezone.utc).isoformat(),sources=sums(),registry_sha256=sha(HERE/'registry.json'),registered_visits=757),f,indent=2);f.write('\n')
    verify()
if __name__=='__main__': (register if sys.argv[1]=='register' else verify)()
