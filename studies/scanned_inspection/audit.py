"""Independent recomputation of source support, paid path lengths, and task pair membership."""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import math

def overlap(x,y):
    edges=[max(x[0],y[0]),max(x[1],y[1]),min(x[2],y[2]),min(x[3],y[3])]
    area=max(0,edges[2]-edges[0])*max(0,edges[3]-edges[1])
    return area/((x[2]-x[0])*(x[3]-x[1])+(y[2]-y[0])*(y[3]-y[1])-area)
def in_source(row,c):
    pred=row['detector'][c]
    return bool(pred[1] is not None and any(count>=64 and overlap(pred[1],box)>=.35 for _,count,box in row['source'].get(c,[])))
def run(live,model):
    counts=Counter();exact=[];by_policy={}
    rates=json.loads(model.read_bytes())['precision']
    for f in sorted(live.glob('*/*.json')):
        raw=json.loads(f.read_bytes());paths=raw['paths']
        assert set(paths)=={p for j in raw['jobs'].values() for p in [j['path'][:i] for i in range(len(j['path'])+1)]}
        counts['starts']+=1;counts['distinct_demanded_route_prefixes']+=len(paths)
        for p,row in paths.items():
            assert len(row['pixels'])==64 and len(row['segmentation'])==64 and len(p)<=3
            for c,v in row['detector'].items():
                confidence,box=v
                level=0 if confidence<.2 or box is None else (1 if confidence<.65 else 4 if confidence<.85 else 7)+min(2,int(3*(box[0]+box[2])/512))
                assert row['symbol'][c]==level and row['localized'][c]==in_source(row,c)
                counts['independent_region_and_symbol_checks']+=1
        for name,j in raw['jobs'].items():
            pair,m,policy=name.split('/');left,right=pair.split('+');p=j['path']
            history=[paths[p[:i]] for i in range(len(p)+1)]
            rate=lambda row,c:rates[c]['rate'][2 if row['symbol'][c]>=7 else 1 if row['symbol'][c]>=4 else 0]
            opts=[(rate(v,left)*rate(u,right),i,k) for i,v in enumerate(history) for k,u in enumerate(history) if m=='separate' or i==k]
            r,i,k=max(opts,key=lambda x:x[0]);proof=(i,k) if r>.5 else ()
            assert tuple(j['proof'] or [])==proof
            support=bool(proof and in_source(history[i],left) and in_source(history[k],right))
            assert j['supported']==support and j['unsupported']==bool(proof and not support)
            dist=sum(x['travel'] for x in history[1:])
            assert math.isclose(j['metres'],dist,abs_tol=1e-9)
            utility=(1 if support else -1 if proof else 0)-(.035*len(p)+.05*dist)
            assert math.isclose(j['return_utility'],utility,abs_tol=1e-9)
            counts['contract_policy_jobs']+=1;counts['purchased_photos_charged_including_shared_origins']+=len(history)
            if len(p)>=2:counts['multiple_paid_next_actions']+=1
            acc=by_policy.setdefault(policy,Counter());acc['issued']+=bool(proof);acc['supported']+=support
    return {'checks':dict(counts),'by_policy':{k:dict(v) for k,v in by_policy.items()}}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('live',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.live,a.model),indent=2)+'\n')
