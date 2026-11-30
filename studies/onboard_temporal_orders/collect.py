import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from mission import HERE,OLD,Recorded,Order,config,merge
from temporal_lock import verify
POLICIES=('selective','four_worlds','resolve_current','always','pass')
def boot():
    global sim,threshold
    verify();sim=Recorded();threshold=json.loads((OLD/'fit.json').read_text())['threshold']
def worker(args):
    i,w,target,k=args;folder=HERE/'test_raw'/f'{i:03d}'/f'w{w}'/f't{target}'/k
    if (folder/'mission.json').is_file() and (folder/'trace.npz').is_file():return
    c=config(i,w);plan=Order(k,target,threshold);row,tr=sim.mission(c,plan,folder,predict=plan.read)
    raw=row['reads'];current=plan.read(raw[1]['feat']) if len(raw)>=2 else -1
    if len(raw)>=3:current=merge(current,plan.read(raw[2]['feat']))
    row.update(config=c,target=target,final_memory=[plan.read(raw[0]['feat']) if raw else -1,current],
               current_stability_20ms=[sim.lo,sim.hi,sim.n])
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'trace.npz',trajectory=tr)
    tmp=folder/'mission.tmp';tmp.write_text(json.dumps(row,separators=(',',':'))+'\n');tmp.replace(folder/'mission.json')
def layout(i):
    for w in range(4):
        for target in (0,1):
            for name in POLICIES:
                worker((i,w,target,name))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=16);a=p.parse_args();verify()
    with ProcessPoolExecutor(a.workers,initializer=boot) as ex:
        futures=[ex.submit(layout,i) for i in range(80)]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            print(n,'/ 80 full layouts',flush=True)
