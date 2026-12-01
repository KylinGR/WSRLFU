"""Prefer a genuinely common first physical move; report every locked smaller square."""
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import linprog
from engine import ROOT,CONDITIONS,load,merge,Oracle,game

class Rescale:
    def __init__(self,orig,h):self.orig=orig; self.k=2*h; self.policies={}
    def get(self,x,a='*'):
        x=np.array(x)*self.k;pid,c=self.orig.get(x,a);v=c*[1,self.k,self.k];self.policies[pid]={'root':self.orig.policies[pid]['root'],'coef':v.tolist()};return pid,v
    def value(self,x,a='*'):
        _,v=self.get(x,a);return v[0]+v[1:]@x

def go():
    zall=json.loads((ROOT/'frozen_policies.json').read_text());rows={}
    for s,f in CONDITIONS:
        z=zall[f'{s}/{f}'];pol=z['policies'];hulls={a:np.array([pol[i]['coef'] for i in g['active']]) for a,g in z['hulls'].items()};orig=Oracle(merge(load('fit')),s,f)
        @lru_cache(None)
        def S(action,h):
            best=-np.inf
            for r in hulls['*']:
                d=hulls[action]-r;res=linprog([0,0,-1],A_ub=np.c_[-d[:,1:],np.ones(len(d))],b_ub=d[:,0],bounds=[(0,h),(0,h),(None,None)],method='highs');assert res.success;best=max(best,-res.fun)
            return max(0.,best)
        boxes=[]
        for h in [.125,.25,.375,.5]:
            fun=Rescale(orig,h);roots={a:S(a,h) for a in hulls if a!='*'};tests={a:game(fun,a) for a in ('*','side')};boxes.append(dict(h=h,root_regrets=roots,common=[a for a,r in roots.items() if r<1.e-8],complete={a:q['value'] for a,q in tests.items()},bounds={a:q['bound_gap'] for a,q in tests.items()},supports={a:q['support'] for a,q in tests.items()}))
        interval=None
        if S('side',0.)<1e-8:
            l,r=0.,.5
            if S('side',.5)<1e-8:l=.5
            else:
                for _ in range(35):
                    m=(l+r)/2
                    if S('side',m)<1e-8:l=m
                    else:r=m
            interval=[l,r]
        rows[f'{s}/{f}']=dict(boxes=boxes,side_common_to_h=interval)
        print(s,f,interval,[(x['h'],x['common'],round(x['complete']['side'],4)) for x in boxes],flush=True)
    (ROOT/'nested.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':go()
