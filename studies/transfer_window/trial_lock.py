from pathlib import Path
import json,hashlib,datetime,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(split):
    source=json.loads((HERE/'lock.json').read_text())['sources']
    for k,v in source.items():
        if sha(ROOT/k)!=v:raise ValueError(k)
    if split=='test':
        if sha(HERE/'bank.json')!=(HERE/'bank.sha256').read_text().strip():raise ValueError('fit bank')
def freeze():
    old=HERE.parent/'onboard_temporal_orders/lock.json'
    data=json.loads(old.read_text())['files']
    for p in [old,*[HERE/n for n in ('PROTOCOL.md','apparatus.py','logic.py','collect.py','trial_lock.py','analyze.py')]]:data[str(p.relative_to(ROOT))]=sha(p)
    assert not (HERE/'fit_raw').exists() and not (HERE/'test_raw').exists() and not (HERE/'lock.json').exists()
    (HERE/'lock.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=data),indent=2)+'\n');verify('fit')
if __name__=='__main__':freeze();print(sha(HERE/'lock.json'))
