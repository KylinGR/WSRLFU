"""Collect geometry- and priority-neutral calibration shifts with the parent's exact plant."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
P=Path(__file__).resolve().parent
T=P.parents[1]/'priority_patrol';sys.path.insert(0,str(T))
from scene import Tower,TRACE

@lru_cache(None)
def tower(h):return Tower(h)

def one(i):
    base=1343100001;rs=np.random.default_rng(base+i)
    c=dict(i=i,seed=base+i,split='online_calibration',world=int(np.random.default_rng(base+20000).permutation(64)[i]),
           mu=float(rs.uniform(.72,.92)),height=(2.4,2.7,3.)[i%3],offset=float(rs.uniform(-.02,.02)),yaw=float(rs.uniform(-.025,.025)))
    sim=tower(c['height']);raw=P/'fit_raw';file=raw/f'layout_{i:03d}.json'
    if file.exists() and file.with_suffix('.npz').exists():return
    rows={};tracks={}
    for d in ('up','down'):
        for a in ('early','pass','return'):
            rows[d+'_'+a],tracks[d+'_'+a]=sim.patrol(c,d,a)
    z=file.with_suffix('.tmp.npz');np.savez_compressed(z,**tracks);z.replace(file.with_suffix('.npz'))
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(dict(config=c,trace_fields=TRACE,rows=rows),separators=(',',':'),allow_nan=False)+'\n');tmp.replace(file)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--workers',type=int,default=18);args=cli.parse_args()
    (P/'fit_raw').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:list(pool.map(one,range(60)))
