import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    j=json.loads((H/'lock.json').read_bytes())
    for n,h in j['files'].items():
        if sha(ROOT/n)!=h:raise ValueError(n)
    return j
if __name__=='__main__':
    if sys.argv[1]=='make':
        assert not (H/'lock.json').exists() and not list(H.glob('live_*.jsonl*')) and not (H/'gold.json').exists()
        fs=[H/x for x in ('geometry.py','geometry.json','PROTOCOL.md','sensor.py','planner.py','trial.py','fit.json','live.py','score.py','freeze.py')]
        fs.extend(H.parent/'robot_home_rgb'/x for x in ('observations.py','vision.py','source.py'))
        j=dict(utc=datetime.now(timezone.utc).isoformat(),files={str(p.relative_to(ROOT)):sha(p) for p in fs},
               detector_sha256=sha(Path.home()/'.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'),
               test_layouts=87,train_layouts=71)
        (H/'lock.json').write_text(json.dumps(j,indent=2)+'\n')
    print(sha(H/'lock.json'),len(check()['files']))
