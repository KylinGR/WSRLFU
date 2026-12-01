"""Exact continuous, group-wise envelope comparison with local Bellman recourse."""
from itertools import combinations
import numpy as np
from model import eval_tree,given

def nodes_poly(tree):
    v=[]
    for actions in tree:
        pts=np.unique(np.concatenate([np.array([0.,1.])]+[v[j][0] for a in actions for _,j in a.after]));res=[]
        for a in actions:
            res.append(a.fixed+a.sources[0]*pts+sum(p*np.interp(pts,*v[j]) for p,j in a.after))
        new=[]
        for left,right in combinations(res,2):
            d=left-right;ix=np.where(d[1:]*d[:-1]<0)[0];new.extend(pts[ix]+(pts[ix+1]-pts[ix])*d[ix]/(d[ix]-d[ix+1]))
        cuts=np.unique(np.r_[pts,new]);vs=np.min([np.interp(cuts,pts,col) for col in res],axis=0)
        v.append((cuts,vs))
    return v[-1]

def exact(model):
    trees,groups,w,base=model;G=max(groups)+1
    polys=[[nodes_poly(t) for t in ss] for ss in trees]; margins=np.array([base[0]-base[1],base[1]-base[0]]);witness=np.zeros((2,G));sizes=[];grid=np.linspace(0,1,41);lower=margins.copy()
    for g in range(G):
        sites=np.nonzero(groups==g)[0];knots=np.unique(np.concatenate([polys[r][i][0] for r in range(2) for i in sites]));sizes.append(len(knots))
        diffs=sum((1 if r==0 else -1)*w[r,i]*np.interp(knots,*polys[r][i]) for r in range(2) for i in sites)
        check=sum((1 if r==0 else -1)*w[r,i]*eval_tree(trees[r][i],grid) for r in range(2) for i in sites)
        for r,sgn in enumerate([1,-1]):
            j=int(np.argmax(sgn*diffs));witness[r,g]=knots[j];margins[r]+=sgn*diffs[j];lower[r]+=max(sgn*check)
    verification=[abs((given(model,x)[r]-given(model,x)[1-r])-margins[r]) for r,x in enumerate(witness)]
    assert max(verification)<1e-7 and min(margins-lower)>-1e-7
    return dict(gaps=margins.tolist(),witnesses=witness.tolist(),witness_error=max(verification),grid_lower_bounds=lower.tolist(),max_group_knots=max(sizes),sum_group_knots=sum(sizes))
