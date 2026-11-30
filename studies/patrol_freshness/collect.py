"""Collect locked paired branch probes and two independently driven closed-loop missions per layout."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import numpy as np
from logic import QUERIES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE={'dev':1397620001,'test':1397640001}
N={'dev':6,'test':128}
FROZEN=('PROTOCOL.md','logic.py','apparatus.py','collect.py','analyze.py')


def design(split,i):
    base=BASE[split]
    block,r=divmod(i,64)
    factor=np.random.default_rng(base+10000+block).permutation(64)[r]
    rng=np.random.default_rng(base+i)
    return dict(split=split,i=i,seed=base+i,old=int(factor%4),touch=int(factor//4%4),command=int(factor//16),
                active_query=QUERIES[(r+block)%4],height=(2.4,2.7,3.)[int(rng.integers(3))],
                mu=float(rng.uniform(.72,.92)),offset=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.025,.025)))


def dump(p,x):
    stage=p.with_suffix('.part')
    stage.write_text(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
    stage.replace(p)


def check():
    for rel,h in json.loads((HERE/'lock.json').read_bytes())['files'].items():
        assert sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel


def lock():
    assert not (HERE/'lock.json').exists() and not (HERE/'test_raw').exists()
    tower_lock=json.loads((HERE.parent/'priority_patrol/lock.json').read_bytes())
    source={k:v for k,v in tower_lock['files'].items() if not k.startswith('studies/priority_patrol/')}
    for p in [HERE/f for f in FROZEN]:
        source[str(p.relative_to(ROOT))]=sha256(p.read_bytes()).hexdigest()
    dump(HERE/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sizes=N,seed_base=BASE,files=source))
    check()


def boot():
    global robot
    from apparatus import Facility
    robot=Facility()


def one(job):
    from apparatus import TRACE_FIELDS
    split,i=job
    p=HERE/(split+'_raw')/f'layout_{i:03}.json'
    if p.exists() and p.with_suffix('.npz').exists():
        return i
    c=design(split,i)
    traces={};rows={}
    for policy in ('pass','return','selective','dependency_change'):
        rows[policy],traces[policy]=robot.mission(c,policy,c['active_query'])
    temp=p.with_suffix('.part.npz')
    np.savez_compressed(temp,**traces);temp.replace(p.with_suffix('.npz'))
    dump(p,dict(config=c,trace_fields=TRACE_FIELDS,rows=rows))
    return i


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('dev','test','lock'))
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args()
    if a.stage=='lock':
        lock()
    else:
        if a.stage=='test':
            check()
        (HERE/(a.stage+'_raw')).mkdir(exist_ok=True)
        with ProcessPoolExecutor(a.workers,initializer=boot) as pool:
            for j,i in enumerate(pool.map(one,((a.stage,i) for i in range(N[a.stage])))):
                if a.stage=='dev' or (j+1)%16==0:
                    print(j+1,flush=True)
