from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,hashlib,datetime,sys
import numpy as np
from physical import HERE,SideWindow,scripted,layout
ROOT=HERE.parents[1]
TAGS=('pass','wait','descend','s_pass','s_wait','s_descend')
N={'fit':36,'test':72,'online':18}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
def verify(split):
    stage=json.loads((HERE/'acquisition_lock.json').read_text())
    for k,v in stage['files'].items():
        if sha(ROOT/k)!=v:raise ValueError(k)
    if split!='fit':
        lock=json.loads((HERE/'evaluation_lock.json').read_text())
        for k,v in lock['files'].items():
            if sha(ROOT/k)!=v:raise ValueError(k)
def freeze_acquisition():
    assert not any((HERE/x).exists() for x in ('acquisition_lock.json','fit_raw','test_raw','online_raw'))
    old=HERE.parent/'transfer_window/lock.json'
    files=json.loads(old.read_bytes())['sources']
    for p in (old,*[HERE/n for n in ('PROTOCOL.md','physical.py','optics.py','collect.py')]):
        files[str(p.relative_to(ROOT))]=sha(p)
    dump(HERE/'acquisition_lock.json',dict(files=files,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
def boot(split):
    global sim,plans
    verify(split)
    sim=SideWindow()
    if split=='online':
        from planning import Controller
        plans=json.loads((HERE/'plans.json').read_bytes())
def job(spec):
    split,i,typ,lead=spec
    online=split=='online'
    for name in (('exact_signed','exact_forecast','pouct4096_signed','pouct4096_forecast') if online else TAGS):
        folder=HERE/(split+'_raw')/f'{i:03d}'/f'{lead}_{typ}'/name
        if (folder/'episode.json').is_file() and (folder/'motion.npz').is_file():continue
        c=layout('test' if online else split,i,typ,lead)
        if online:
            from planning import Controller
            cb=Controller(plans['0.875'][name],lead)
        else:cb=scripted(name)
        row,track=sim.run_branch(c,cb,folder);row['executor']=name
        np.savez_compressed(folder/'motion.npz',track=track,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=folder/'episode.tmp';tmp.write_text(json.dumps(row,separators=(',',':'))+'\n');tmp.replace(folder/'episode.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['freeze',*N]);p.add_argument('--workers',type=int,default=26);a=p.parse_args()
    if a.split=='freeze':freeze_acquisition();sys.exit()
    verify(a.split);jobs=list(product([a.split],range(N[a.split]),(0,1),(8,31)))
    with ProcessPoolExecutor(a.workers,initializer=boot,initargs=(a.split,)) as ex:
        for k,f in enumerate(as_completed([ex.submit(job,j) for j in jobs]),1):
            f.result()
            if k%8==0 or k==len(jobs):print(k,len(jobs),flush=True)
