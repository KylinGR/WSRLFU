from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,sys,datetime,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'window_belief_search'
ROOT=HERE.parents[1]
sys.path.insert(0,str(PARENT))
from physical import SideWindow,scripted,layout as original
TAGS=('pass','wait','descend','s_pass','s_wait','s_descend')
N=480
def cfg(base,i,typ,lead):
    g=np.random.default_rng(base+i);k=i%3
    return dict(i=i,seed=base+i,cargo=typ,lead=float(lead),height=(2.4,2.7,3.)[(i//3)%3],
       mu=float(g.uniform(.77,.92)),light=float(g.uniform(.37,.91)),offset=float(g.uniform(-.018,.018)),yaw=float(g.uniform(-.028,.028)),
       shelf_x=float((4.30 if k==0 else 2.56)+g.uniform(-.025,.025)),wing_x=float((3.33 if k==2 else 6.25)+g.uniform(-.035,.035)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    assert not (HERE/'raw').exists() and not (HERE/'lock.json').exists()
    for i,t,l in product(range(72),(0,1),(8,31)):assert cfg(1511300001,i,t,l)==original('test',i,t,l)
    files={}
    for lock in ('acquisition_lock.json','evaluation_lock.json'):
        path=PARENT/lock;files.update(json.loads(path.read_bytes())['files']);files[str(path.relative_to(ROOT))]=sha(path)
    for p in (HERE/'PROTOCOL.md',HERE/'score.py',HERE/'replicate.py'):
        files[str(p.relative_to(ROOT))]=sha(p)
    (HERE/'lock.json').write_text(json.dumps(dict(files=files,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True,indent=2)+'\n')
def verify():
    for k,v in json.loads((HERE/'lock.json').read_bytes())['files'].items():assert sha(ROOT/k)==v,k
def boot():
    global sim
    sim=SideWindow()
def job(cell):
    i,t,l=cell;c=cfg(1511700001,i,t,l)
    for tag in TAGS:
        path=HERE/'raw'/f'{i:03d}'/f'{l}_{t}'/tag
        if (path/'episode.json').exists() and (path/'motion.npz').exists():continue
        row,track=sim.run_branch(c,scripted(tag),path);row['executor']=tag
        np.savez_compressed(path/'motion.npz',track=track,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=path/'episode.tmp';tmp.write_text(json.dumps(row,separators=(',',':'))+'\n');tmp.replace(path/'episode.json')
def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=('freeze','run'));p.add_argument('--workers',type=int,default=60);a=p.parse_args()
    if a.task=='freeze':freeze();return
    verify();all_cells=list(product(range(N),(0,1),(8,31)))
    with ProcessPoolExecutor(a.workers,initializer=boot) as ex:
        for k,f in enumerate(as_completed([ex.submit(job,v) for v in all_cells]),1):
            f.result()
            if k%32==0 or k==len(all_cells):print('physical cells complete',k,'/',len(all_cells),flush=True)
    (HERE/'complete.json').write_text(json.dumps(dict(cells=len(all_cells),integrations=6*len(all_cells),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
if __name__=='__main__':main()
