"""Plan from actual paid Go2 sensor observations during physics integration."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import argparse,hashlib,json,sys
import numpy as np
from model import CELLS,HERE,MATCH,Environment,receipt
from upstream import Online,stream
sys.path.insert(0,str(MATCH))
from collect import config
from scene import MovedBuilding,B_X,END

@lru_cache(None)
def planner(cell):
    env=Environment(cell,'fit')
    return env,Online(env)

@lru_cache(None)
def simulator(g):
    return MovedBuilding(g)

def fallback(geometry,contract,history):
    if ('D',1) not in history:return 'D'
    observations={site:o for site,o in history if site!='D'}
    digits=[(observations.get(s,8)//(3**j))%3 for s in 'AB' for j in range(2)]
    if 2 not in digits or (contract=='verdict' and 1 in digits):return 'F'
    return next((s for s in ('BA' if geometry=='split' else 'AB') if s not in observations),'F')

def run(job):
    i,cell,requested,budget=job;g,contract=CELLS[cell]
    env,solver=planner(cell);engine=simulator(g);engine.setup(config('test',i))
    c=json.loads((HERE/'tuning.json').read_bytes())['chosen']
    seed=1342030001+i;history=();early='';late='';e=[];l=[];stage=0;deck='lower';okay=True;decisions=[]
    engine.mark('start')
    while okay:
        n=env.nodes.get(history)
        search=bool(n and len(n.actions)>1)
        if search:a,_=solver.action(n,budget,c,stream(seed,cell,budget,history))
        elif n:a=n.actions[0]
        else:a=fallback(g,contract,history)
        decisions.append(dict(h=str(history),a=a,search=search))
        if a=='F':break
        if a=='D':
            okay=engine.transfer(True) and engine.walk(B_X);deck='upper';stage=1
            engine.mark('service_before_request',bool(okay))
            if not requested:break
            history+=(('D',1),);continue
        if stage:late+=a
        else:early+=a
        side='AB'.index(a);x,_,dest=engine.station(side)
        if dest!=deck:
            okay=engine.transfer(dest=='upper') and engine.walk(x)
            if okay:deck=dest
        destlog=l if stage else e
        if okay:okay=engine.read(side,destlog)
        if okay:history+=((a,receipt(destlog[-1])),)
    if stage==0:engine.mark('service_before_request',False)
    if okay and deck=='lower':okay=engine.transfer(True)
    if okay:okay=engine.walk(END['up'])
    engine.mark('finish',bool(okay))
    # Cold archived sensor outputs and precomputed policy are used only after execution.
    path=MATCH/'test_raw'/f'layout_{i:03d}.json';tag=early+'|'+late
    row=json.loads(path.read_bytes())['geometries'][g][tag]
    assert engine.events==row['events'] and e==row['early_reads'] and l==row['late_reads']
    assert abs(engine.d.time-row['seconds'])<1.e-10 and bool(okay and not engine.fail)==row['service']
    trace=np.asarray(engine.track,np.float32)
    with np.load(path.with_suffix('.npz')) as z:assert np.array_equal(trace,z[g+'_'+tag])
    pol=reference()[(cell,budget,seed)]
    for d in decisions:
        if d['h'] in pol:assert d['a']==pol[d['h']]
    return dict(layout=i,cell=cell,requested=requested,budget=budget,seed=seed,service=row['service'],tag=tag,
                decisions=decisions,samples=len(trace),seconds=row['seconds'],trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest())

@lru_cache(None)
def reference():
    return {(r['cell'],r['budget'],r['seed']):r['policy'] for r in json.loads((HERE/'policies.json').read_bytes())}

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--workers',type=int,default=12);args=cli.parse_args()
    jobs=list(product(range(6),range(4),(False,True),(128,8192)))
    with ProcessPoolExecutor(args.workers) as pool:r=list(pool.map(run,jobs))
    out=dict(missions=len(r),completed=sum(x['service'] for x in r),real_online_planner_calls=sum(d['search'] for x in r for d in x['decisions']),
             trajectory_samples=sum(x['samples'] for x in r),all_events_receipts_and_trajectories_exact=True,rows=r)
    (HERE/'live.json').write_text(json.dumps(out,indent=2)+'\n')
