"""Exact per-root regret over a box when at least one of two arms is affine."""
from itertools import product
import numpy as np
from scipy.optimize import linprog

def root_gap(graph,h,who,other,lo,hi):
    """max_x[V_who(x) - V_other(x)]. Positive means the root is refuted."""
    choices=graph[h]
    a,b=choices[who],choices[other]
    if not a.after and not b.after:
        delta=np.array(a.sources)-np.array(b.sources)
        return float(a.fixed-b.fixed+np.sum(delta*np.where(delta>=0,hi,lo)))
    if not b.after:
        # Maximize the chosen arm's concave lower envelope minus an affine
        # competitor. Bellman hypograph inequalities allow optimal recourse
        # to be different for every model completion.
        s=len(lo);n=s+h+1
        objective=np.zeros(n);objective[:s]=b.sources;objective[-1]=-1
        constraints=[];rhs=[]
        for node,options in enumerate(graph[:h+1]):
            for act in ([a] if node==h else options):
                row=np.zeros(n);row[s+node]=1.;row[:s]=-np.asarray(act.sources)
                for p,child in act.after:row[s+child]-=p
                constraints.append(row);rhs.append(act.fixed)
        sol=linprog(objective,A_ub=constraints,b_ub=rhs,
                    bounds=list(zip(lo,hi))+[(None,None)]*(h+1),method='highs')
        if not sol.success:
            raise RuntimeError(sol.message)
        return float(-sol.fun-b.fixed)
    if not a.after:
        # Affine minus a pointwise minimum of affine costs is convex; a
        # bounded box attains its maximum at some vertex.
        vals=[]
        for x in product(*[(l,u) if u>l else (l,) for l,u in zip(lo,hi)]):
            value=[]
            for node,options in enumerate(graph[:h]):
                q=[act.fixed+np.dot(act.sources,x)+sum(p*value[k] for p,k in act.after) for act in options]
                value.append(min(q))
            ca=a.fixed+np.dot(a.sources,x)
            cb=b.fixed+np.dot(b.sources,x)+sum(p*value[k] for p,k in b.after)
            vals.append(ca-cb)
        return float(max(vals))
    return None
