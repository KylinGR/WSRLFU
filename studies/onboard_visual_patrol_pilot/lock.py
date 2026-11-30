from pathlib import Path
import datetime,hashlib,json,sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
def sums():
    local=('PROTOCOL.md','scene.py','atrium.py','trial.py','fitted.py','fit.json','analyze.py','lock.py')
    supported=json.loads((HERE.parent/'priority_patrol/lock.json').read_text())['files']
    files={k:v for k,v in supported.items() if not k.startswith('studies/priority_patrol/')}
    for name in local:
        f=HERE/name;files[str(f.relative_to(BASE))]=hashlib.sha256(f.read_bytes()).hexdigest()
    return files
def verify():
    records=json.loads((HERE/'lock.json').read_text())['files']
    for k,h in records.items():
        if hashlib.sha256((BASE/k).read_bytes()).hexdigest()!=h:raise ValueError(k)
if __name__=='__main__':
    if (HERE/'lock.json').exists():verify()
    else:
        assert not(HERE/'test_raw').exists()
        (HERE/'lock.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=sums()),indent=2)+'\n');verify()
