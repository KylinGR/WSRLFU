"""Are the same archive permissions dispensable if every deployed decision is deterministic?"""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix,hstack,vstack
from records import dump,load

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"curved_patrol_permissions"))
from study import CLOCKS,DOMAINS,PERMISSIONS,Branches,SequenceGame,INDEX,allowed,coefficients,separate,save_vector,load_vector
from plans import pareto,compile_plans


def permitted_candidates(game,mask):
    cost=game.total[:4,INDEX["loss"]].T
    future=defaultdict(list);front={}
    for r in reversed(range(len(game.b))):
        flow=game.flow[r]
        parent=next((j for j,sign in flow.items() if sign<0),None)
        choices=[]
        for j,sign in flow.items():
            if sign<0 or not mask[j]:
                continue
            sub=[(cost[j],(j,))]
            for child in future[j]:
                sub=pareto([(v+w,ids+extra) for v,ids in sub for w,extra in front[child]])
            choices.extend(sub)
        front[r]=pareto(choices)
        if parent is not None:future[parent].append(r)
    plans=np.zeros((len(front[0]),len(mask)))
    for k,(vec,ids) in enumerate(front[0]):
        plans[k,list(ids)]=1.
        assert np.max(abs(plans[k]@cost-vec))<1e-7
        assert np.allclose(game.A@plans[k],game.b) and not plans[k,~mask].any()
    return plans


def integer_box(g,mask,values):
    c=g.total[:4,INDEX["loss"]]
    n=len(mask)
    a=vstack([hstack((g.A,csr_matrix((len(g.b),1)))),hstack((csr_matrix(c),-np.ones((4,1))))],format="csr")
    constraints=LinearConstraint(a,np.r_[g.b,[-np.inf]*4],np.r_[g.b,values])
    sol=milp(np.r_[np.zeros(n),1.],integrality=np.r_[np.ones(n),0],bounds=Bounds(np.r_[np.zeros(n),-np.inf],np.r_[mask,np.inf]),
             constraints=constraints,options={"mip_rel_gap":0.,"time_limit":180.})
    assert sol.success,sol.message
    x=np.rint(sol.x[:-1])
    assert np.max(abs(g.A@x-g.b))<1e-8 and not x[~mask].any()
    return float(max(c@x-values)),float(sol.mip_dual_bound)


def fit(out):
    data=Branches("fit");tables={};frozen={}
    mix=load(HERE.parent/"curved_patrol_permissions"/"fit.json")
    for clock in CLOCKS:
        game=SequenceGame(data,clock,8)
        coeff=coefficients(game)
        refs,_=compile_plans(game);ref=coeff@refs.T
        by={};deploy={}
        for p in PERMISSIONS:
            mask=allowed(game,p)
            candidates=permitted_candidates(game,mask)
            planes=coeff@candidates.T
            box_values=(game.total[:4,INDEX["loss"]]@refs.T).min(axis=1)
            upper,lower=integer_box(game,mask,box_values)
            by[p]={};deploy[p]={}
            for d in DOMAINS:
                vals=[separate(plane,ref,d) for plane in planes.T]
                k=min(range(len(candidates)),key=lambda i:(round(vals[i][0],9),i))
                value,worst=vals[k]
                if d=="box":
                    assert max(abs(upper-value),abs(lower-value))<2e-6,(p,clock,value,upper,lower)
                change=value-by.get("both",{}).get(d,{}).get("value",value)
                mixrow=mix["clocks"][clock]["domains"][d][p]
                by[p][d]=dict(value=value,permission_value=change,full_mixed_gap=value-mixrow["high"],
                              mixed_permission_value=mixrow["permission_value"],worst=worst.tolist(),
                              feasible_frontier=len(candidates))
                if d=="box":
                    by[p][d]["independent_binary_bounds"]=[lower,upper]
                deploy[p][d]=save_vector(game,candidates[k])
        tables[clock]=by;frozen[clock]=deploy
    dump(out/"deterministic_frozen.json",frozen)
    dump(out/"deterministic_fit.json",dict(frozen_sha256=sha256((out/"deterministic_frozen.json").read_bytes()).hexdigest(),clocks=tables))


def score(out):
    source=out/"deterministic_frozen.json"
    trained=load(out/"deterministic_fit.json")
    assert trained["frozen_sha256"]==sha256(source.read_bytes()).hexdigest()
    data=Branches("test");frozen=load(source);tables={}
    for clock in CLOCKS:
        game=SequenceGame(data,clock,8);coef=coefficients(game)
        refs,_=compile_plans(game);ref=coef@refs.T
        r={}
        for p in PERMISSIONS:
            r[p]={}
            for d in DOMAINS:
                x=load_vector(game,frozen[clock][p][d],allowed(game,p))
                best,worst=separate(coef@x,ref,d)
                r[p][d]=dict(value=best,delta_vs_full=best-r["both"].get(d,{}).get("value",best),worst=worst.tolist())
        tables[clock]=r
    dump(out/"deterministic_test.json",dict(fit_controller_sha256=trained["frozen_sha256"],clocks=tables))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("fit","test"));p.add_argument("--out",type=Path,default=HERE)
    a=p.parse_args();(fit if a.stage=="fit" else score)(a.out)
