"""Finite schedule risks and exact early certificates over a partially read historical model."""
from collections import defaultdict
from itertools import product
import numpy as np
BOOK=('none','early','late')
FEE=(0,10,12)
def selector(rows,age,speed):
    for sub in ([x for x in rows if x['age']==age and x['speed']==speed],[x for x in rows if x['age']==age],rows):
        if sub:return sub
def specs(stage):
    # Exclude the three constant preview contingencies: each reproduces a direct action for an extra cent.
    if stage is not None:return [(a,(i,i)) for i,a in enumerate(BOOK)]
    return [(a,(i,i)) for i,a in enumerate(BOOK)]+[('preview',s) for s in product(range(3),repeat=2) if s[0]!=s[1]]
class Problem:
    def __init__(self,rows,stage):
        self.rows=rows if stage is None else [x for x in rows if x['status']==stage];self.spec=specs(stage)
        self.root=[a for a,v in self.spec];self.c=np.zeros(len(self.spec),int);raw={}
        for x in self.rows:
            for action,k in enumerate(x['keys'],1):
                if k is None:continue
                if k in raw:raise ValueError('same physical coordinate pair repeated in distinct calibration gates')
                raw[k]=tuple(int(plan[x['status']]==action) for r,plan in self.spec)
            for i,(r,plan) in enumerate(self.spec):self.c[i]-=FEE[plan[x['status']]]+int(r=='preview')
        self.buckets=defaultdict(list)
        for k,pattern in raw.items():
            if any(pattern):self.buckets[pattern].append(k)
        self.patterns=list(self.buckets);self.keys=[self.buckets[p] for p in self.patterns]
        self.X=np.array(self.patterns,dtype=int).T if self.patterns else np.empty((len(self.spec),0),int)
    def state(self,memory):
        known=[];unknown=[]
        for keys in self.keys:
            known.append(sum(int(memory[k]==1) for k in keys if k in memory))
            unknown.append([k for k in keys if k not in memory])
        return self.c+100*self.X@np.array(known,int),unknown
    def possible(self,low,remaining,mode):
        X=self.X;K=len(self.root);cost=low
        if mode=='separate':
            hi=cost+100*X@remaining
            # A plan's own upper and each alternative's lower may use incompatible values of one shared source.
            pair=np.tile(cost,(K,1))-hi[:,None]
        else:
            # Raise each unknown outcome used by the challenger; lower the others. This weakly improves
            # the same challenger against EVERY competitor simultaneously because every incidence is binary.
            corners=cost[None,:]+100*((X*remaining)@X.T)
            pair=corners-np.diag(corners)[:,None]
        tie=(np.arange(K)[None,:]<np.arange(K)[:,None]).astype(int)
        gap=np.max(pair+tie,axis=1);alive=np.flatnonzero(gap<=0)
        roots={self.root[i] for i in alive}
        return roots,gap,alive
    def verify_generic(self,low,rem,expected):
        from scipy.optimize import milp,Bounds,LinearConstraint
        # Independently minimize max rival-minus-candidate including the deterministic integer tie margin.
        # Four or fewer integer unknown-count coordinates replace interchangeable historical keys.
        K=len(self.root);G=len(rem);yes=[]
        if not G:return {self.root[int(np.argmax(low))]}==expected
        for i in range(K):
            A=np.column_stack((100*(self.X-self.X[i]),-np.ones(K)));tie=(np.arange(K)<i).astype(int)
            res=milp(c=np.r_[np.zeros(G),1.],integrality=np.r_[np.ones(G),0],bounds=Bounds(np.r_[np.zeros(G),-np.inf],np.r_[rem,np.inf]),
                     constraints=LinearConstraint(A,-np.inf,low[i]-low-tie),options={'presolve':True})
            assert res.success,res.message
            if res.fun<.5:yes.append(i)
        return {self.root[i] for i in yes}==expected
    def choose(self,cache,oracle,method,collector=None):
        if not self.rows:return 'none',[]
        total=[]
        if method=='full':
            for group in self.keys:
                for k in group:
                    if k not in cache:cache[k]=oracle(k);total.append(k)
            low,_=self.state(cache);return self.root[int(np.argmax(low))],total
        if method=='fixed':return 'early',total
        low,unknown=self.state(cache);rem=np.array([len(v) for v in unknown],int)
        if method=='midpoint':return self.root[int(np.argmax(2*low+100*self.X@rem))],total
        mode='separate' if method.startswith('separate') else 'shared'
        while True:
            roots,gap,alive=self.possible(low,rem,mode)
            if collector is not None and mode=='shared':collector(self,low,rem,roots)
            if len(roots)==1:return next(iter(roots)),total
            cand=np.flatnonzero(rem);assert len(cand)
            def priority(g):
                x=self.X[:,g];old=set(roots);imp=sum(self.root[a]!=self.root[b] and x[a]!=x[b] for i,a in enumerate(alive) for b in alive[i+1:])
                if method.endswith('ordered'):
                    static=sum(self.root[a]!=self.root[b] and x[a]!=x[b] for a in range(len(x)) for b in range(a));return (-static,unknown[g][0])
                r2=rem.copy();r2[g]-=1
                a0,z0,i0=self.possible(low,r2,mode);a1,z1,i1=self.possible(low+100*x,r2,mode)
                return (max(len(a0),len(a1)),len(a0)+len(a1),len(i0)+len(i1),-imp,unknown[g][0])
            g=min(cand,key=priority);k=unknown[g].pop(0);rem[g]-=1
            v=oracle(k);cache[k]=v;total.append(k);low=low+100*self.X[:,g]*int(v==1)
