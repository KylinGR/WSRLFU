"""Collect each physically possible first action and later return on a common world."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HEIGHT=(2.4,2.7,3.0)
SIZES={'dev':6,'test':320}
BASE={'dev':1273400001,'test':1273500001}
FIELDS=('PROTOCOL.md','contracts.py','scene.py','collect.py','evaluate.py')
SCENE_SOURCES=('matched_station_move/scene.py','multifloor_patrol/multifloor_scene.py','pan_viewpoint/pan_scene.py',
               'dog_patrol_circuit/pilot.py','dog_passage/simulator.py','dog_passage/vendor/go2_policy.onnx',
               'dog_passage/vendor/go2_runtime.py','dog_passage/vendor/unitree_go2/go2.xml')

def dump(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)

def checksum(path):
    return sha256(path.read_bytes()).hexdigest()

def design(split,i):
    rng=np.random.default_rng(BASE[split]+i)
    block=i//64
    ordering=np.random.default_rng(BASE[split]+20000+block).permutation(64)
    return dict(i=i,seed=BASE[split]+i,split=split,world=int(ordering[i%64]),mu=float(rng.uniform(.72,.92)),
                height=HEIGHT[int(rng.integers(3))],offset=float(rng.uniform(-.02,.02)),yaw=float(rng.uniform(-.025,.025)))

def lock():
    if (HERE/'lock.json').exists() or (HERE/'test_raw').exists():
        raise RuntimeError('Protocol already locked or test collection started')
    files=[HERE/p for p in FIELDS]+[HERE.parent/p for p in SCENE_SOURCES]
    files+=list(sorted((HERE.parent/'dog_passage/vendor/unitree_go2/assets').glob('*')))
    dump(HERE/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),count=SIZES,
        files={str(p.relative_to(ROOT)):checksum(p) for p in files}))

def check():
    for p,digest in json.loads((HERE/'lock.json').read_text())['files'].items():
        assert checksum(ROOT/p)==digest,p

def boot():
    global towers
    towers={}

def collect_one(task):
    from scene import Tower,TRACE
    split,i=task
    target=HERE/(split+'_raw')/f'layout_{i:03d}.json'
    arr=target.with_suffix('.npz')
    if target.exists() and arr.exists():
        return i
    c=design(split,i)
    if c['height'] not in towers:
        towers[c['height']]=Tower(c['height'])
    sim=towers[c['height']]
    rows={}
    track={}
    for direction in ('up','down'):
        for branch in ('early','pass','return'):
            key=direction+'_'+branch
            rows[key],track[key]=sim.patrol(c,direction,branch)
    tmp=arr.with_suffix('.part.npz')
    np.savez_compressed(tmp,**track)
    tmp.replace(arr)
    dump(target,dict(config=c,trace_fields=TRACE,rows=rows))
    return i

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('dev','lock','test'))
    parser.add_argument('--workers',type=int,default=30)
    args=parser.parse_args()
    if args.stage=='lock':
        lock()
        sys.exit()
    if args.stage=='test':
        check()
    (HERE/(args.stage+'_raw')).mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers,initializer=boot) as pool:
        for j,i in enumerate(pool.map(collect_one,((args.stage,i) for i in range(SIZES[args.stage])))):
            if (j+1)%20==0 or args.stage=='dev':
                print(args.stage,j+1,flush=True)
