"""Same native six-branch collector, separate sealed source and seed namespace."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/'priority_patrol'
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('old_native_collector',OLD/'collect.py')
native=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=native
spec.loader.exec_module(native)
native.BASE={'test':1277900001}
native.HERE=HERE

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def lock():
    if (HERE/'test_raw').exists() or (HERE/'lock.json').exists():
        raise RuntimeError('Already locked or collected')
    old=json.loads((OLD/'lock.json').read_text())
    for p,h in old['files'].items():
        assert digest(ROOT/p)==h,p
    files=[HERE/p for p in ['PROTOCOL.md','run.py','score.py','study_decisions.json','audit.py']]
    inventory={**old['files'],str((OLD/'independent.py').relative_to(ROOT)):digest(OLD/'independent.py'),**{str(p.relative_to(ROOT)):digest(p) for p in files}}
    record={'utc':datetime.now(timezone.utc).isoformat(),'n':320,'q':.25,'penalty':120,
            'generating_seed':1277900001,'files':inventory}
    (HERE/'lock.json').write_text(json.dumps(record,indent=2)+'\n')

def validate():
    for p,h in json.loads((HERE/'lock.json').read_text())['files'].items():
        assert digest(ROOT/p)==h,p

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['lock','collect','validate'])
    ap.add_argument('--workers',type=int,default=46)
    args=ap.parse_args()
    if args.mode=='lock': lock()
    else:
        validate()
        if args.mode=='collect':
            (HERE/'test_raw').mkdir(exist_ok=True)
            with ProcessPoolExecutor(args.workers,initializer=native.boot) as ex:
                for j,_ in enumerate(ex.map(native.collect_one,(('test',i) for i in range(320)))):
                    if j%40==39:print('completed',j+1,flush=True)
