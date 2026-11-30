from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,random,secrets,sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'reachable_rgb_handover'
SRC=HERE.parent/'learned_view_evidence'
FILES=('PROTOCOL.md','certificate.py','evidence.py','pose_reference.py','study.py','registry.py',
 '../reachable_rgb_handover/evaluate_routes.py','../reachable_rgb_handover/observer.joblib',
 '../learned_view_evidence/views.py','../learned_view_evidence/model.py','../learned_view_evidence/acquire.py',
 '../mobile_view_risk/source.py','../mobile_view_risk/reference.py','../mobile_view_risk/vision.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,j):
    with p.open('x') as f:json.dump(j,f,indent=2,sort_keys=True);f.write('\n')
def guard(part):
    freeze=json.loads((HERE/'lock.json').read_bytes())
    assert {s:sha(HERE/s) for s in FILES}==freeze['files'] and sha(HERE/'registry.json')==freeze['registry_sha256']
    if part=='test':
        assert sha(HERE/'authorization.json')==(HERE/'authorization.sha256').read_text().strip()
def register():
    groups=json.loads((PREV/'registry.json').read_bytes()); info=Path('/tmp/semantic-arkit-metadata.csv')
    old=json.loads((SRC/'registry.json').read_bytes());assert sha(info)==old['metadata_sha256']
    buckets={}
    for v in csv.DictReader(info.open()):
        if v['fold']=='Training':buckets.setdefault(v['visit_id'],[]).append(v)
    order=[]
    for row in groups['calibration']+groups['test']:
        vs=sorted(buckets[row['visit_id']],key=lambda v:int(v['video_id']))
        if len(vs)>=3:order.append(vs[2])
    assert len(order)==len({v['visit_id'] for v in order})==725
    assert not {r['visit_id'] for r in order}.intersection(v['visit_id'] for v in old['training'])
    for v in order:
        for name in ('semantic-arkit-frames','semantic-learned-view-frames','semantic-reachable-rgb-frames','semantic-issued-frames'):
            assert not (Path('/tmp')/name/v['video_id']).exists()
    seed=secrets.randbits(160);order.sort(key=lambda r:int(r['visit_id']));random.Random(seed).shuffle(order)
    write(HERE/'registry.json',dict(entropy=str(seed),calibration=order[:483],test=order[483:]))
    write(HERE/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),registry_sha256=sha(HERE/'registry.json'),files={s:sha(HERE/s) for s in FILES}))
    guard('calibration')
if __name__=='__main__':register()
