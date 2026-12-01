"""δ-blind runtime transcripts; the model oracle is used only at design time."""
from functools import lru_cache
from itertools import product
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'priced_archive_patrol';sys.path.insert(0,str(PREV))
from model import Planner,load,merge,MOTORS,ORDER,ranked
from registry import SIZES,SERVICES
CORNERS=np.array(list(product([0.,.5], repeat=2)))
SHIFTS=[*map(tuple,CORNERS),(.25,.25),(.1,.4),(.4,.1)]
CONDITIONS=[('late12',0),('late12',8),('free-clock',8),('dock-only',8)]

def encode(s):return '/'.join('n' if v is None else str(v) for v in s)
def coord(x):return tuple(round(float(z),13) for z in x)
def coef_at(c,x):return c[0]+np.dot(c[1:],x)

class Twin(Planner):
    def __init__(self,b,service,fee,drift):
        super().__init__(b,service,fee,None);self.theta=tuple(drift)
    def terminal_lines(self,st,a):
        sig,r,s,l,u=st;k=int(a!='descend');bit=(l,u)[k]; time,seen,bad=self.table[sig is not None,r,s,sig,a]; harm=self.wrong*bad-self.omit*seen
        prob=.5 if bit<0 else bit;delta=0 if bit<0 else 1-2*bit
        base=harm[0,:]+prob*(harm[1,:]-harm[0,:]); slope=delta*(harm[1,:]-harm[0,:]);return time,base,slope,k
    def leaf(self,state,motor,physical=False):
        assert not physical
        t,base,slope,k=self.terminal_lines(state,motor);sel=base+slope*self.theta[k];return float(t+self.omit+np.minimum(0,sel).sum()),tuple(bool(v < -1.e-9) for v in sel)

class Oracle:
    def __init__(self,bank,service,fee):self.bank=bank;self.service=service;self.fee=fee;self.cache={};self.policies={}
    def at(self,x):
        key=coord(x)
        if key in self.cache:return self.cache[key]
        p=Twin(self.bank,self.service,self.fee,key);_,_,q=p.dp(p.root); ret={}
        for rootact in q:
            table={}; seen={}
            def follow(st,a):
                tag=encode(st)
                if tag in seen:
                    assert table[tag][0]==a;return seen[tag]
                if a in MOTORS:
                    _,mask=p.leaf(st,a);mask=np.array(mask);time,bas,sl,src=p.terminal_lines(st,a);v=np.zeros(3);v[0]=time+p.omit+bas[mask].sum();v[1+src]=sl[mask].sum();table[tag]=[a,mask.tolist()]
                else:
                    table[tag]=[a,None];v=np.zeros(3);v[0]=self.fee*int(a.startswith('read'))
                    for pr,ch in p.children(st,a):v+=pr*follow(ch,p.dp(ch)[1])
                seen[tag]=v;return v
            plane=follow(p.root,rootact);assert abs(coef_at(plane,key)-q[rootact])<1e-7
            signature=hashlib.sha256(json.dumps(table,sort_keys=True,separators=(',',':')).encode()).hexdigest();self.policies.setdefault(signature,dict(actions=table,root=rootact,coef=plane.tolist()));ret[rootact]=signature
        # Inference side of deployed controls does not retain the model or planning coordinate.
        ret['*']=ret[ranked(q)];self.cache[key]=ret;p.dp.cache_clear();return ret
    def get(self,x,restriction='*'):
        key=self.at(x)[restriction];return key,np.array(self.policies[key]['coef'])
    def value(self,x,restriction='*'):return coef_at(self.get(x,restriction)[1],x)

def game(oracle,root):
    from scipy.optimize import linprog
    from scipy.linalg import null_space
    opt=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    oracle_v=np.array([oracle.value(x) for x in CORNERS]);pids={oracle.get(x,root)[0] for x in [*CORNERS,[.25,.25]]};trace=[]
    for j in range(300):
        ids=sorted(pids);costs=np.array([[coef_at(oracle.policies[i]['coef'],x) for x in CORNERS] for i in ids]);reg=costs-oracle_v;m=len(ids)
        a=linprog(np.r_[np.zeros(m),1],A_ub=np.c_[reg.T,-np.ones(4)],b_ub=np.zeros(4),A_eq=[np.r_[np.ones(m),0]],b_eq=[1],bounds=[(0,1)]*m+[(None,None)],method='highs',options=opt)
        b=linprog([0,0,0,0,-1],A_ub=np.c_[-reg,np.ones(m)],b_ub=np.zeros(m),A_eq=[[1,1,1,1,0]],b_eq=[1],bounds=[(0,1)]*4+[(None,None)],method='highs',options=opt)
        assert a.success and b.success and abs(a.fun+b.fun)<1e-7
        q=np.maximum(0,b.x[:4]);q/=q.sum();mu=q@CORNERS;new,plane=oracle.get(mu,root);lb=coef_at(plane,mu)-q@oracle_v;ub=a.fun;trace.append(dict(n=len(ids),lower=lb,upper=ub,adversary=q.tolist(),mean=mu.tolist()))
        if ub-lb<=1e-8:break
        assert new not in pids,(j,ub,lb);pids.add(new)
    else:raise AssertionError('no convergence')
    w=np.where(a.x[:m]>1e-10,a.x[:m],0.);w/=w.sum()
    while np.count_nonzero(w)>3:
        idx=np.flatnonzero(w); slopes=np.array([oracle.policies[ids[k]]['coef'][1:] for k in idx]);mat=np.vstack([np.ones(len(idx)),slopes.T]);direction=null_space(mat)[:,0]
        scores=[coef_at(oracle.policies[ids[k]]['coef'],mu) for k in idx];assert max(scores)-min(scores)<1e-7
        step=min(w[idx][direction>1e-12]/direction[direction>1e-12]);w[idx]-=step*direction;w[abs(w)<1e-10]=0;assert min(w)>-1e-10
    w/=w.sum();rc=w@reg;assert max(rc)<=ub+1e-7 and max(rc)>=lb-1e-7
    return dict(root=root,value=ub,bound_gap=max(0,ub-lb),iterations=len(trace),trace=trace,support=[dict(id=ids[i],p=float(w[i]),root=oracle.policies[ids[i]]['root']) for i in np.flatnonzero(w)],corner_regrets=rc.tolist(),vertex_oracle_cost=oracle_v.tolist())
