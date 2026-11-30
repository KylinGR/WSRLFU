"""Collect matched native motor paths for both physical gauge placements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scene import HERE, MovedBuilding, TAGS, TRACE
from multifloor_scene import HEIGHT

SPLITS = {'dev':(1251900001,6),'fit':(1251910001,60),'test':(1251920001,240)}

def config(split,i):
    first,count=SPLITS[split]
    if not 0<=i<count:
        raise ValueError((split,i))
    seed=first+i;rng=np.random.default_rng(seed)
    return dict(i=i,split=split,seed=seed,world=int(rng.integers(16)),
                mu=float(rng.uniform(.72,.92)),offset=float(rng.uniform(-.02,.02)),
                yaw=float(rng.uniform(-.025,.025)),height=HEIGHT[i%3],geometry_bin=i%3)

def init():
    global sims
    sims={name:MovedBuilding(name) for name in TAGS}

def finish(split,i,rows,traces):
    path=HERE/f'{split}_raw'/f'layout_{i:03d}.json'
    path.parent.mkdir(exist_ok=True)
    tracefile=path.with_suffix('.npz');tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**traces);tmp.replace(tracefile)
    doc=dict(config=config(split,i),trace_fields=TRACE,geometries=rows)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)

def branch(spec):
    split,i,name,tag=spec
    row,trace=sims[name].route(config(split,i),tag)
    return i,name,tag,row,trace

def one(spec):
    split,i=spec;path=HERE/f'{split}_raw'/f'layout_{i:03d}.json'
    if path.exists() and path.with_suffix('.npz').exists():
        return i
    rows={};traces={}
    for name,tags in TAGS.items():
        rows[name]={}
        for tag in tags:
            _,_,_,r,t=branch((split,i,name,tag))
            rows[name][tag]=r;traces[name+'_'+tag]=t
    finish(split,i,rows,traces)
    return i

def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);p.add_argument('--workers',type=int,default=32)
    p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int)
    a=p.parse_args();split=a.split
    if split!='dev':
        if not (HERE/'freeze.json').exists():raise RuntimeError('Missing pre-calibration study lock')
        sources={name:sha256((HERE/name).read_bytes()).hexdigest() for name in ('scene.py','collect.py')}
        manifest=json.loads((HERE/'freeze.json').read_bytes())
        if not all(digest in json.dumps(manifest) for digest in sources.values()):raise RuntimeError('Unrecognized motor sources')
    if split=='test' and not (HERE/'fit.sha256').exists():
        raise RuntimeError('Missing fitted study lock')
    ids=range(a.start,a.stop if a.stop is not None else SPLITS[split][1])
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        if split=='dev':
            jobs=[(split,i,n,t) for i in ids for n,tags in TAGS.items() for t in tags]
            grouped={i:({n:{} for n in TAGS},{}) for i in ids}
            for i,n,t,row,trace in pool.map(branch,jobs):
                rows,traces=grouped[i];rows[n][t]=row;traces[n+'_'+t]=trace
            for i,(rows,traces) in grouped.items():finish(split,i,rows,traces)
        else:
            for count,i in enumerate(pool.map(one,[(split,i) for i in ids]),1):
                if count%10==0:print(count,flush=True)
if __name__=='__main__':main()
