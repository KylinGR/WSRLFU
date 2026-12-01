"""Uniform regret between two adaptive roots on a finite acyclic decision/chance graph."""
from collections import defaultdict
import warnings
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix

def solve(graph,first,rival,lo,hi,limit=12):
    lo=np.asarray(lo);hi=np.asarray(hi);d=len(lo);lower=list(lo);upper=list(hi);integ=[0]*d
    def var(l,u,binary=False):
        j=len(lower);lower.append(float(l));upper.append(float(u));integ.append(int(binary));return j
    row=[];col=[];data=[];lhs=[];rhs=[]
    def constraint(coeff,l,h):
        n=len(lhs);lhs.append(l);rhs.append(h)
        for k,v in coeff.items():
            if v: row.append(n);col.append(k);data.append(float(v))
    def active(a):
        todo=[j for p,j in a.after if p]; visited=set()
        while todo:
            j=todo.pop()
            if j in visited:continue
            visited.add(j);todo.extend(k for option in graph[j] for p,k in option.after if p)
        return sorted(visited)
    def exp(a,refs):
        co=defaultdict(float);co.update({k:s for k,s in enumerate(a.sources) if s})
        for p,j in a.after:
            if p:co[refs[j]]+=p
        return co
    def bounds(a,co):
        b=float(a.fixed);return (b+sum(v*(lower[k] if v>=0 else upper[k]) for k,v in co.items()),b+sum(v*(upper[k] if v>=0 else lower[k]) for k,v in co.items()))
    exps=[];constant=0
    for side,chosen in enumerate([first,rival]):
        root=graph[-1][chosen];refs={}
        for j in active(root):
            aa=graph[j];ee=[exp(a,refs) for a in aa];ranges=[bounds(a,e) for a,e in zip(aa,ee)];lb=min(l for l,h in ranges);ub=min(h for l,h in ranges);v=var(lb,ub);refs[j]=v
            if side and len(aa)>1:
                z=[var(0,1,True) for _ in aa];constraint({x:1 for x in z},1,1)
            for t,(a,e) in enumerate(zip(aa,ee)):
                eq={k:-val for k,val in e.items()};eq[v]=1
                if not side:constraint(eq,-np.inf,a.fixed)
                else:
                    M=max(0.,ranges[t][1]-lb) if len(aa)>1 else 0.
                    if len(aa)>1:eq[z[t]]=-M
                    constraint(eq,a.fixed-M,np.inf)
        exps.append(exp(root,refs));constant+=(1 if side==0 else -1)*root.fixed
    objective=np.zeros(len(lower))
    for r,e in enumerate(exps):
        for k,val in e.items():objective[k]+=(r*2-1)*val
    matrix=coo_matrix((data,(row,col)),shape=(len(lhs),len(lower))).tocsc();cons=LinearConstraint(matrix,lhs,rhs) if lhs else None
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options')
        out=milp(objective,integrality=np.asarray(integ),bounds=Bounds(lower,upper),constraints=cons,options={'mip_rel_gap':0.,'time_limit':float(limit),'threads':1})
    incumbent=None if out.fun is None else float(constant-out.fun);best=getattr(out,'mip_dual_bound',None);upper_bound=float(constant-best) if best is not None else incumbent if out.success else None
    return dict(status=int(out.status),message=out.message,gap=incumbent,upper=upper_bound,proof_gap=None if upper_bound is None or incumbent is None else upper_bound-incumbent,variables=len(lower),constraints=len(lhs),binary=sum(integ),nonzeros=len(data),bnb_nodes=getattr(out,'mip_node_count',None))
