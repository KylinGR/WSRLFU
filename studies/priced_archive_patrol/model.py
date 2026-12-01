"""Fit native transition/receipt summaries and solve a finite charged observation tree."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np
from registry import MOTORS,SERVICES
HERE=Path(__file__).resolve().parent
TOL=1.e-9
ORDER=MOTORS+('side','read0','read1')
def ranked(cost):
    best=min(cost.values())
    return next(a for a in ORDER if a in cost and cost[a]<=best+TOL)
def load(split):
    return [json.loads(p.read_bytes()) for p in sorted((HERE/'native'/split).glob('*/*.json'))]
def merge(rows):
    groups=defaultdict(list);nav=defaultdict(Counter)
    for r in rows:
        key=(r['side_path'],r['root_delay'],r['side_delay'],r['side'],r['route']);groups[key].append(r)
        if r['side_path'] and r['side_delay']==0 and r['route']=='pass':
            nav[r['root_delay']][r['side']]+=1
        assert r['front']==0
        if r['receipt']:
            assert len(r['receipt'])==4 and len({(q['cargo'],q['open']) for q in r['receipt']})==4
            assert all(q['y']==-1 and not q['eligible'] for q in r['receipt'] if not q['open'])
    built={}
    for key,lst in groups.items():
        # For each current optical state and named observation, the mass
        # eligible to save omission, and the submass a declaration would harm.
        seen=np.zeros((2,2));bad=np.zeros((2,2))
        for r in lst:
            for q in r['receipt']:
                y=q['y']
                if y<0 or not r['served']:continue
                seen[q['open'],y]+=1
                if not(q['eligible'] and q['cargo']==y):bad[q['open'],y]+=1
        denom=2*len(lst)
        built[key]=(sum(r['elapsed'] for r in lst)/len(lst),seen/denom,bad/denom)
    return built,{k:{s:c/sum(ct.values()) for s,c in ct.items()} for k,ct in nav.items()}
class Planner:
    def __init__(self,bank,service,fee,drift,omit=90,wrong=180):
        self.table,self.nav=bank;self.service=service;self.early,self.late=SERVICES[service]
        self.fee=fee;self.drift=drift;self.omit=omit;self.wrong=wrong
    def opposite(self,bit):
        return .5 if bit<0 else self.drift+(1-2*self.drift)*bit
    def leaf(self,state,motor,physical=False):
        sig,r,s,lower,upper=state
        key=sig is not None,r,s,sig,motor
        time,seen,bad=self.table[key]
        aligned=lower if motor=='descend' else upper
        p=aligned if physical else self.opposite(aligned)
        odds=np.array([1-p,p])
        d=odds@(self.wrong*bad-self.omit*seen)
        return float(time+self.omit+np.minimum(0,d).sum()),tuple(d < -TOL)
    def children(self,state,a):
        sig,r,s,l,u=state
        if a=='side':
            assert sig is None
            return [(p,(v,r,s,l,u)) for v,p in self.nav[r].items()]
        j=int(a[-1]);delay=self.early if sig is None else self.late
        assert delay is not None and (l,u)[j]<0
        return [(.5,(sig,r+(delay if sig is None else 0),s+(delay if sig is not None else 0),
                      b if j==0 else l,b if j==1 else u)) for b in (0,1)]
    def purchases(self,state):
        sig,r,s,l,u=state
        return ['read'+str(j) for j,bit in enumerate((l,u)) if bit<0 and (sig is None or self.late is not None)]
    @lru_cache(None)
    def dp(self,state,budget=2):
        sig=state[0]
        q={a:self.leaf(state,a)[0] for a in MOTORS}
        if sig is None:q['side']=sum(p*self.dp(t,budget)[0] for p,t in self.children(state,'side'))
        if budget:
            for a in self.purchases(state):
                q[a]=self.fee+sum(p*self.dp(t,budget-1)[0] for p,t in self.children(state,a))
        a=ranked(q);return q[a],a,q
    def determinate_motors(self,state,free_clock):
        sig,r,s,l,u=state;completions=[]
        for x,y in product(([0,1] if l<0 else [l]),([0,1] if u<0 else [u])):
            filled=(sig,0 if free_clock else r,0 if free_clock else s,x,y)
            q=self.dp(filled,0)[2]
            completions.append(((x,y),{a:v-min(q.values()) for a,v in q.items()}))
        common=[a for a in completions[0][1] if all(row[a]<=TOL for _,row in completions)]
        return common,completions
    @lru_cache(None)
    def action(self,method,state):
        if method=='joint':return self.dp(state)[1]
        if method in ('never','midpoint'):return self.dp(state,0)[1]
        if method=='one_total':return self.dp(state,1)[1]
        if method=='prefetch':
            asks=self.purchases(state)
            return asks[0] if state[0] is None and asks else self.dp(state,0)[1]
        if method=='one_step':
            q=self.dp(state,0)[2].copy()
            for a in self.purchases(state):q[a]=self.fee+sum(p*self.dp(t,0)[0] for p,t in self.children(state,a))
            return ranked(q)
        if method in ('legacy','legacy_clock'):
            common,rows=self.determinate_motors(state,method=='legacy')
            if common:return next(a for a in ORDER if a in common)
            asks=self.purchases(state)
            if not asks:return self.dp(state,0)[1]
            if method=='legacy_clock':return self.action('one_step',state)
            scores={}
            for a in asks:
                j=int(a[-1]);total=0.
                for b in (0,1):
                    cell=[v for z,v in rows if z[j]==b]
                    total+=.5*min(max(v[k] for v in cell) for k in cell[0])
                scores[a]=total
            return ranked(scores)
        raise ValueError(method)
    @property
    def root(self):return (None,0,0,-1,-1)
def write(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
