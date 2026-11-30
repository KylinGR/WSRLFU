"""Fit an empirical four-inspection dynamic program before opening any held-out pixel or mask."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from observations import HERE, TRAIN

UNKNOWN='unknown'
NEGATIVE='no'
SOURCES=('PROTOCOL.md','observations.py','vision.py','policy.py','score.py')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def validate_lock():
    lock=json.loads((HERE/'fit_lock.json').read_text())
    for name,value in lock.items():
        if sha(HERE/name)!=value:
            raise RuntimeError('Fit lock mismatch: '+name)
def load_rows(path):
    return sorted((json.loads(l) for l in path.read_text().splitlines() if l),key=lambda r:(r['home'],r['recording'],r['block']))
def iou(a,b):
    if a is None: return 0.
    x0,y0=max(a[0],b[0]),max(a[1],b[1])
    x1,y1=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0.,x1-x0)*max(0.,y1-y0)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.
def field_summary(row,cut=.30):
    fields=row['views']
    refs=[v['ref'] for v in fields]
    truth='P' if 'P' in refs else ('N' if all(a=='N' for a in refs) else 'I')
    valid=[any(iou(v['box'],b)>=cut for b in v['qualifying']) for v in fields]
    return truth,valid
def outcome(row,action,bought,cut=.30):
    if action==UNKNOWN:
        return 'unknown'
    t,supported=field_summary(row,cut)
    if t=='I':
        return 'indeterminate'
    if action==NEGATIVE:
        if t!='N':return 'wrong'
        return 'supported' if len(bought)==4 else 'coincidental'
    if t!='P':return 'wrong'
    if action=='uncited_yes':return 'coincidental'
    j=int(action[-1])
    if j not in bought:raise ValueError('Witness was not bought')
    return 'supported' if supported[j] else 'coincidental'
def terminal_cost(status,price=20,ignore_support=False):
    return {'supported':0.,'coincidental':0. if ignore_support else price,'wrong':price,'unknown':6.,'indeterminate':6.}[status]
def bin_score(v):
    return int(np.searchsorted((.05,.25,.75),v,side='right'))
def state_key(state):
    return ''.join('-' if a<0 else str(a) for a in state)
def available(state):
    return tuple(i for i,x in enumerate(state) if x<0)
def observed_state(state,cam,value):
    s=list(state);s[cam]=value;return tuple(s)
class EmpiricalObserver:
    def __init__(self,rows):
        records=Counter(r['recording'] for r in rows)
        nrec=Counter({home:len({r['recording'] for r in rows if r['home']==home}) for home in TRAIN})
        self.mass=np.array([1/(len(TRAIN)*nrec[r['home']]*records[r['recording']]) for r in rows])
        self.bins=np.array([[bin_score(v['score']) for v in r['views']] for r in rows],dtype=int)
        self.gold=[field_summary(r) for r in rows]
        self.count=len(rows)
    @lru_cache(None)
    def local(self,state,unguarded=False):
        w=self.mass.copy()
        for j,s in enumerate(state):
            if s>=0:w*=.2**np.abs(self.bins[:,j]-s)
        w/=w.sum()
        rem=available(state)
        probs={j:np.bincount(self.bins[:,j],weights=w,minlength=4).tolist() for j in rem}
        choices={UNKNOWN:6.}
        allowed=[f'yes{j}' for j,x in enumerate(state) if x>0]
        if not rem or unguarded:allowed.append(NEGATIVE)
        if unguarded:allowed.append('uncited_yes')
        for action in allowed:
            if action==NEGATIVE:
                losses=np.fromiter((0. if t=='N' else 20. if t=='P' else 6. for t,s in self.gold),dtype=float,count=self.count)
            elif unguarded:
                losses=np.fromiter((0. if t=='P' else 20. if t=='N' else 6. for t,s in self.gold),dtype=float,count=self.count)
            else:
                j=int(action[-1])
                losses=np.fromiter((0. if s[j] else 6. if t=='I' else 20. for t,s in self.gold),dtype=float,count=self.count)
            choices[action]=float(w@losses)
        return choices,probs
    def plan(self,order=None,full=False,single=None,unguarded=False):
        table={}
        @lru_cache(None)
        def solve(state):
            rem=available(state);stop,pred=self.local(state,unguarded)
            choices=dict(stop)
            cams=rem if order is None else tuple(j for j in order if j in rem)[:1]
            if full and rem:
                choices={};cams=rem[:1]
            if single is not None:
                if len(rem)==4:
                    choices={};cams=(single,)
                else:cams=()
            for j in cams:
                values=[solve(observed_state(state,j,s)) for s in range(4)]
                choices[f'buy{j}']=1.+sum(q*v for q,v in zip(pred[j],values))
            action=min(choices,key=lambda a:round(choices[a],12))
            table[state_key(state)]=action
            return choices[action]
        root=solve((-1,)*4)
        return root,table

def execute(row,table):
    state=(-1,)*4;trail=[]
    while True:
        action=table[state_key(state)]
        if not action.startswith('buy'):return action,trail
        j=int(action[-1]);assert j not in trail;trail.append(j)
        state=observed_state(state,j,bin_score(row['views'][j]['score']))
def threshold_run(row,order,threshold):
    trail=[]
    for j in order:
        trail.append(j)
        if row['views'][j]['score']>=threshold:return f'yes{j}',trail
    return NEGATIVE,trail
def fit(path):
    rows=load_rows(path)
    assert set(r['home'] for r in rows)==set(TRAIN)
    model=EmpiricalObserver(rows)
    output={'counts':dict(Counter(r['home'] for r in rows)),'train_receipts_sha256':sha(path),'policies':{}}
    for name,kwargs in [('dynamic',{}),('full',{'full':True}),('unguarded',{'unguarded':True})]:
        cost,table=model.plan(**kwargs)
        output['policies'][name]={'cost':cost,'table':table}
    fixed=[]
    for order in permutations(range(4)):
        cost,table=model.plan(order=order);fixed.append((cost,order,table))
    best,order,table=min(fixed,key=lambda x:(round(x[0],12),x[1]))
    output['policies']['fixed']={'cost':best,'order':order,'table':table}
    single=[]
    for j in range(4):
        cost,t=model.plan(single=j);single.append((cost,j,t))
    best,j,t=min(single,key=lambda x:(round(x[0],12),x[1]))
    output['policies']['single']={'cost':best,'camera':j,'table':t}
    selections=[]
    for order in permutations(range(4)):
        for threshold in (.25,.5,.75,.9):
            c=[]
            for row in rows:
                a,b=threshold_run(row,order,threshold)
                c.append(len(b)+terminal_cost(outcome(row,a,b)))
            selections.append((float(model.mass@c),order,threshold))
    cost,order,threshold=min(selections,key=lambda x:(round(x[0],12),x[1],x[2]))
    output['policies']['threshold']={'cost':cost,'order':order,'threshold':threshold}
    (HERE/'fit.json').write_text(json.dumps(output,sort_keys=True,separators=(',',':'))+'\n')
    (HERE/'fit_lock.json').write_text(json.dumps({n:sha(HERE/n) for n in (*SOURCES,'fit.json')},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('train_receipts',type=Path);a=p.parse_args();fit(a.train_receipts)
