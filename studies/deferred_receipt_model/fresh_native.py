"""Two independent online physics controllers; no alternative route outcomes consulted."""
import argparse,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from domains import native as calibration
from planner import LazySource,exact
from query_order import best_worst,next_cell
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'rgb_alias_patrol'))
from trace_test import LoggedScene
import native as rig
from optics import preview,decode

def check():
    lock=json.loads((HERE/'fresh_lock.json').read_bytes())
    for path,digest in lock['files'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path

def boot():
    global sim,graph,costs,seeds
    sim=LoggedScene();graph,costs,_=calibration()
    seeds=json.loads((HERE/'fresh_registry.json').read_bytes())['seeds']

def controller(name,log):
    prior=np.array([.125,.875])
    provider=LazySource(prior,costs,[0.,0.],[90.,90.])
    front_done=False
    def select(stage,feature,clock):
        nonlocal front_done
        if stage=='terminal':
            answer=decode(feature) if feature is not None else -1
            receipt=next((r for r in reversed(sim.receipts) if r['kind']=='cargo' and r['turned']),None)
            if receipt is None:answer=-1
            log.append({'stage':stage,'returned':int(answer),'photo':receipt['raw_sha'] if answer>=0 else None})
            return int(answer)
        available=any(r['kind']==stage and r['turned'] for r in sim.receipts)
        signal=int(preview(feature)) if available else -1
        node=2 if stage=='front' else signal
        new=[]
        if node<0 or (stage=='front' and (not available or signal!=0)):
            action='pass' if stage=='front' else 's_pass'
        elif name=='full':
            if not front_done:
                for s in range(2):
                    for _ in range(2):
                        provider.request(s)
                new=list(provider.cells_read);front_done=True
            lo,hi=provider.interval()
            assert np.allclose(lo,hi)
            a=exact(graph,lo,node)[0][-1]
            action=graph[node][a].name
        else:
            start=len(provider.cells_read);sub=graph[:node+1]
            while True:
                worst,a=best_worst(sub,*provider.interval())
                if worst<=1e-9:break
                provider.request(next_cell(sub,provider))
            new=provider.cells_read[start:];action=sub[-1][a].name
        act=action[2:] if stage=='side' else action
        log.append({'stage':stage,'symbol':signal,'action':act,'new_model_cells':new,'clock':float(clock)})
        return act
    return select

def job(v):
    i,g,c=v
    rig.BASE['deferred_fresh']=seeds[i]-i
    config=rig.spec('deferred_fresh',i,g,c,'fixed_optics')
    for name in ('deferred','full'):
        out=HERE/'fresh_raw'/f'{i:03}_{g}_{c}'/name
        out.mkdir(parents=True,exist_ok=True)
        if (out/'episode.json').exists():continue
        log=[];row,trace=sim.run_branch(config,controller(name,log),out)
        row['solver']=name;row['online_model_calls']=log
        np.savez_compressed(out/'motion.npz',trace=trace,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=out/'episode.tmp';tmp.write_text(json.dumps(row,separators=(',',':'))+'\n');tmp.replace(out/'episode.json')
    return 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    check()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=boot) as pool:
        complete=sum(pool.map(job,product(range(24),range(2),range(2))))
    assert complete==96
    (HERE/'fresh_completed.json').write_text('{"completed_worlds":96,"integrations":192}\n')
if __name__=='__main__':main()
