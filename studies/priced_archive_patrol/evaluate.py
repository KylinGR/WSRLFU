"""Heldout factorial replay, with one whole-layout unit per independent randomization."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib,json
import numpy as np
from model import Planner,merge,load,write,HERE
from registry import SERVICES,SIZES,trajectory_keys
METHODS=('joint','one_step','one_total','legacy','legacy_clock','prefetch','never','midpoint','current_oracle')
def index(rows,n):
    by={(r['layout'],r['wing'],r['side_path'],r['root_delay'],r['side_delay'],r['route']):r for r in rows}
    assert len(by)==len(rows)==n*2*len(trajectory_keys())
    return by
def travel(policy,method,data,i,g,h,current=None):
    state=policy.root;trace=[]
    if method=='current_oracle':
        state=(None,0,0,*current);method='never'
    while True:
        a=policy.action(method,state);trace.append(a);sig,r,s,l,u=state
        if a=='side':
            cue=data[i,g,True,r,0,'pass']['side']
            state=(cue,r,s,l,u)
        elif a.startswith('read'):
            j=int(a[-1]);children=policy.children(state,a);state=children[h[j]][1]
        else:
            row=data[i,g,sig is not None,r,s,a];value,signs=policy.leaf(state,a)
            return trace,row,signs
def objective(obs,signs,served,c,omit,wrong):
    y=obs.get('y',-1)
    if y<0 or not signs[y] or not served:return 'omitted',omit
    if y==c and obs['eligible']:return 'correct',0
    return 'wrong',wrong
def assess(pol,method,indexed,n,actual_drift):
    names=['time','fees','correct','omitted','wrong','reads','loss'];layout=[];routes=Counter();root=Counter()
    for i in range(n):
        counts=Counter()
        for g,h in product((0,1),product((0,1),repeat=2)):
            chosen=None if method=='current_oracle' else travel(pol,method,indexed,i,g,h)
            for now in product((0,1),repeat=2):
                weight=np.prod([1-actual_drift if a==b else actual_drift for a,b in zip(h,now)])/16.
                if weight==0:continue
                seq,row,signs=chosen if chosen else travel(pol,method,indexed,i,g,h,now)
                reads=sum(a.startswith('read') for a in seq);cost=row['elapsed']+reads*pol.fee
                for c in (0,1):
                    src=row['source'];obs=next((q for q in row['receipt'] if src>=0 and q['cargo']==c and q['open']==now[src]),{})
                    status,pen=objective(obs,signs,row['served'],c,pol.omit,pol.wrong)
                    for k,v in ((status,1),('time',row['elapsed']),('fees',reads*pol.fee),('reads',reads),('loss',cost+pen)):
                        counts[k]+=weight*v
                    root[seq[0]]+=weight/n;routes['+'.join(seq)]+=weight/n
        assert abs(sum(counts[k] for k in ('wrong','correct','omitted'))-1)<1e-9
        layout.append({k:round(counts[k],10) for k in names})
    return {'mean':{k:float(np.mean([row[k] for row in layout])) for k in names},'layout':layout,
            'root':dict(root),'routes':dict(routes),'model_root':None if method=='current_oracle' else pol.action(method,pol.root)}
def bootstrap(diff):
    n=len(diff);rng=np.random.default_rng(310780191)
    idx=np.concatenate([rng.choice(np.arange(h,n,3),(10000,len(range(h,n,3)))) for h in range(3)],axis=1)
    vals=np.asarray(diff)[idx].mean(axis=1)
    return [float(np.mean(diff)),*map(float,np.quantile(vals,[.025,.975]))]
def lock_fit():
    rows=load('fit');index(rows,SIZES['fit']);built=merge(rows)
    keys=[]
    for service,fee,shift,m in product(SERVICES,(0,8),(0,.15,.5),(45,90,180)):
        p=Planner(built,service,fee,shift,m);keys.append([service,fee,shift,m,p.dp(p.root)[1],p.dp(p.root)[0]])
    write(HERE/'fit_decisions.json',keys)
    import hashlib
    files=['model.py','evaluate.py','ASSESSMENT.md','PROTOCOL.md','registry.py','fit_decisions.json','native_run.py']
    write(HERE/'evaluation_lock.json',{k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in files})
def main():
    import hashlib
    locked=json.loads((HERE/'evaluation_lock.json').read_bytes())
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in locked.items())
    fit=merge(load('fit'));test=index(load('test'),SIZES['test']);grid={};primary=None
    for service,fee,fit_shift,m in product(SERVICES,(0,8),(0,.15,.5),(45,90,180)):
        planner=Planner(fit,service,fee,fit_shift,m)
        for actual in ((0,.15,.5) if fit_shift==0 and m==90 else (fit_shift,)):
            key=f'{service}/{fee}/{fit_shift}/{actual}/{m}'
            results={}
            for method in METHODS:
                pol=Planner(fit,service,fee,0,m) if method=='current_oracle' else planner
                results[method]=assess(pol,method,test,SIZES['test'],actual)
            comp={method:bootstrap([r['loss']-j['loss'] for r,j in zip(rr['layout'],results['joint']['layout'])]) for method,rr in results.items()}
            grid[key]={'means':{k:v['mean'] for k,v in results.items()},'roots':{k:v['root'] for k,v in results.items()},'paired_advantage':comp}
            if (service,fee,fit_shift,actual,m)==('late12',8,.15,.15,90):primary=results
    assert primary
    write(HERE/'results.json',{'layout_n':12,'heldout_native_trajectories':len(test),'primary':primary,'grid':grid})
if __name__=='__main__':
    import sys
    if sys.argv[1]=='seal':lock_fit()
    else:main()
