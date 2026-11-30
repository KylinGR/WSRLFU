"""Prospective fit and test acquisition for the direct-view freight bay."""
import argparse,hashlib,json,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from atrium import HERE,Atrium,B_X,TRACE
FIT=32;TEST=48
def registry(split,i,world):
    if split not in ('fit','test'):raise ValueError(split)
    base={'fit':1491800001,'test':1491900001}[split]
    rng=np.random.default_rng(base+i)
    stratum=('blocked','open','edge_inner','edge_outer')[i%4]
    # All four latent histories on this physical layout share these exogenous drawings.
    loc={'blocked':2.57,'open':4.33,'edge_inner':2.87,'edge_outer':3.00}[stratum]
    jitter={'blocked':.04,'open':.18,'edge_inner':.12,'edge_outer':.12}[stratum]
    return dict(i=i,world=world,seed=base+i,old=world//2,new=world%2,stratum=stratum,
        shelf_x=float(loc+rng.uniform(-jitter,jitter)),height=(2.4,2.7,3.)[(i//4)%3],
        light=float(rng.uniform(.20,.97)),mu=float(rng.uniform(.73,.92)),offset=float(rng.uniform(-.025,.025)),
        yaw=float(rng.uniform(-.033,.033)))
def init():
    global sim
    sim=Atrium()
def worker(job):
    split,i,world,policy=job
    if split=='test':
        from lock import verify
        from fitted import Reader,Planner
        verify();fit=json.loads((HERE/'fit.json').read_text());reader=Reader(fit['threshold'])
    else:
        from atrium import read_class as reader
    d=HERE/(split+'_raw')/f'{i:03d}'/f'w{world}'/policy
    if (d/'mission.json').is_file() and (d/'trace.npz').is_file():return
    c=registry(split,i,world)
    strategy=Planner(fit,policy) if split=='test' and policy in ('bayes','truth_bayes') else policy
    row,tr=sim.mission(c,strategy,d,predict=reader)
    d.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(d/'trace.npz',trajectory=tr)
    tmp=d/'mission.tmp';tmp.write_text(json.dumps(dict(config=c,**row),separators=(',',':'))+'\n');tmp.replace(d/'mission.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('fit','test'));p.add_argument('--workers',type=int,default=12);args=p.parse_args()
    if args.split=='test':
        from lock import verify
        verify()
    pols=('always','no_return') if args.split=='fit' else ('selective','always','no_return','carry','bayes','truth_bayes')
    n=FIT if args.split=='fit' else TEST
    jobs=[(args.split,i,w,k) for i in range(n) for w in range(4) for k in pols]
    with ProcessPoolExecutor(args.workers,initializer=init) as ex:
        futures=[ex.submit(worker,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%40==0:print('completed',i,'/',len(jobs),flush=True)
