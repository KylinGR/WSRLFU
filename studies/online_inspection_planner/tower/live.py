"""Drive the physical three-storey patrol from decisions of the unmodified online solver."""
import argparse,hashlib,json,sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from compare import T,MAIN,PTH,CELLS,ORDERS,pl,stream,read,save,observations,reply,floors
# compare.py installed the parent study ahead of this experiment's own filenames.
from collect import design
from scene import Tower

@lru_cache(None)
def engine(h):return Tower(h)
def run(job):
    i,cell,budget,issued=job
    d,priority=CELLS[cell];env,solver=pl(cell);c=read(MAIN/'tuning.json')['chosen'];seed=1343200001+i
    first,_=solver.action(env.root,budget,c,stream(seed,cell,budget,()))
    log=[]
    def decide(paid):
        row=dict(issued=issued,fields=list(observations(paid)),solver=False);log.append(row)
        if not issued or reply(paid,ORDERS[priority]) is not None:return False
        fs=observations(paid);bits=[fs[2*(f-1)+j] for f in floors(d) for j in range(2)]
        if min(bits)<0:return True
        o=sum(v*2**j for j,v in enumerate(bits));h=(('D',o),);node=env.nodes[h]
        assert len(node.actions)>1
        a,_=solver.action(node,budget,c,stream(seed,cell,budget,h));row['solver']=True;row['choice']=a
        return a=='B'
    cfg=design('test',i);sim=engine(cfg['height'])
    if first=='A':row,trace=sim.patrol(cfg,d,'early')
    else:row,trace=sim.patrol(cfg,d,'pass',decide)
    # The test data are opened only after both acquisition and physical locomotion terminate.
    ref=T/'test_raw'/f'layout_{i:03d}.json';k=d+'_'+row['branch']
    assert row==read(ref)['rows'][k]
    with np.load(ref.with_suffix('.npz')) as z:assert np.array_equal(trace,z[k])
    return dict(layout=i,cell=cell,budget=budget,issued=issued,first=first,branch=row['branch'],log=log,
                service=row['service'],samples=len(trace),trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=product(range(6),range(4),(128,8192),(False,True));rows=list(pool.map(run,jobs))
    save('live.json',dict(missions=len(rows),served=sum(r['service'] for r in rows),root_plans=len(rows),
            destination_plans=sum(z['solver'] for r in rows for z in r['log']),
            dispatch_callbacks=sum(len(r['log']) for r in rows),physical_returns=sum(r['branch']=='return' for r in rows),
            telemetry_samples=sum(r['samples'] for r in rows),rows=rows))
