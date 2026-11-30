import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from policy import HERE,EmpiricalObserver,load_rows,sha,observed_state,state_key,threshold_run,outcome,terminal_cost,validate_lock
from score import inspect,section
FRONT=2
def fit(path):
    validate_lock()
    rows=load_rows(path);m=EmpiricalObserver(rows)
    _,p=m.local((-1,)*4)
    def conditional(table,unguarded=False):
        gold=m.gold
        from functools import lru_cache
        @lru_cache(None)
        def v(state):
            action=table[state_key(state)]
            stop,pred=m.local(state,unguarded)
            if not action.startswith('buy'):return stop[action]
            j=int(action[-1])
            return 1.+sum(q*v(observed_state(state,j,s)) for s,q in enumerate(pred[j]))
        tab=dict(table);tab['----']='buy2'
        return 1.+sum(q*v(observed_state((-1,)*4,FRONT,s)) for s,q in enumerate(p[FRONT])),tab
    output={}
    for name,key in [('dynamic',{}),('unguarded',{'unguarded':True}),('single',{'single':FRONT})]:
        _,tab=m.plan(**key);cost,tab=conditional(tab,name=='unguarded');output[name]={'cost':cost,'table':tab}
    opts=[]
    for order in permutations(range(4)):
        if order[0]!=FRONT:continue
        _,tab=m.plan(order=order);cost,tab=conditional(tab);opts.append((cost,order,tab))
    c,o,t=min(opts,key=lambda x:(round(x[0],12),x[1]));output['fixed']={'cost':c,'order':o,'table':t}
    full={}
    def fill(state):
        rem=[j for j in (2,0,1,3) if state[j]<0];k=state_key(state)
        if not rem:
            s,_=m.local(state);full[k]=min(s,key=lambda a:round(s[a],12));return
        j=rem[0];full[k]=f'buy{j}'
        for v in range(4):fill(observed_state(state,j,v))
    fill((-1,)*4);output['full']={'table':full}
    thresholds=[]
    for _,o,_ in opts:
        for tau in (.25,.5,.75,.9):
            cc=[]
            for r in rows:
                a,reads=threshold_run(r,o,tau);cc.append(len(reads)+terminal_cost(outcome(r,a,reads)))
            thresholds.append((float(m.mass@cc),o,tau))
    c,o,t=min(thresholds,key=lambda x:(round(x[0],12),x[1],x[2]));output['threshold']={'cost':c,'order':o,'threshold':t}
    output['unknown']={'table':{'----':'buy2',**{state_key(observed_state((-1,)*4,2,s)):'unknown' for s in range(4)}}}
    (HERE/'front_fit.json').write_text(json.dumps(output,sort_keys=True,separators=(',',':'))+'\n')
    (HERE/'front_lock.json').write_text(json.dumps({n:sha(HERE/n) for n in ('FRONT_EXTENSION.md','front.py','front_fit.json')},indent=2)+'\n')
def score(path):
    validate_lock()
    lock=json.loads((HERE/'front_lock.json').read_text())
    for n,h in lock.items():assert sha(HERE/n)==h
    rows=load_rows(path);out={}
    from policy import execute,field_summary
    for name,pol in json.loads((HERE/'front_fit.json').read_text()).items():
        detail=[]
        for row in rows:
            a,reads=threshold_run(row,pol['order'],pol['threshold']) if name=='threshold' else execute(row,pol['table'])
            assert reads[0]==FRONT
            t,_=field_summary(row);detail.append(dict(home=row['home'],action=a,path=reads,truth=t,status=outcome(row,a,reads),strict_status=outcome(row,a,reads,.5)))
        homes=sorted({r['home'] for r in detail});sections={h:section(rows,[r for r in detail if r['home']==h]) for h in homes}
        out[name]={'pooled':section(rows,detail),'by_home':sections,'macro_loss':float(np.mean([z['loss_iou30_p20'] for z in sections.values()])),
                   'macro_extra_reads':float(np.mean([z['mean_reads']-1 for z in sections.values()]))}
    (HERE/'front_results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('fit','score'));p.add_argument('path',type=Path);a=p.parse_args()
    (fit if a.phase=='fit' else score)(a.path)
