"""Re-fit and replay anonymous work orders; enumerate complete contingent plans independently."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from evaluate import Prior,plan,ORDERS,POLICIES

HERE=Path(__file__).resolve().parent


def refit(arr):
    table=np.zeros((17,17,17))
    for h,row in zip(arr["train_house"],arr["train_mask"]):
        table[tuple(row)]+=24./int(arr["train_count"][h])
    marg=[]
    for a in range(3):
        v=table.sum(axis=tuple(i for i in range(3) if i!=a))+.5
        marg.append(v/v.sum())
    table+=64*np.einsum("i,j,k->ijk",*marg)
    return table/table.sum()


def rollout(d,values,details,policy):
    raw,fixed,start,mapping,_=details
    seen=0;missing=False;first=None;route=[];at=0;meters=0.
    for step in range(3):
        if policy!="complete" and seen.bit_count()>=2:break
        if policy in ("complete","short_stop"):a=raw[step]
        elif policy=="best_order":a=fixed[step]
        elif step==0:a=start
        elif step==1:a=int(mapping[start][first])
        else:a=next(q for q in range(3) if q not in route)
        route.append(a);meters+=d[at,a+1];at=a+1
        purchased=int(values[a])
        if step==0:first=purchased
        if purchased==16:missing=True
        else:seen|=purchased
    meters+=d[at,4]
    ans="yes" if seen.bit_count()>=2 else "unknown" if missing else "no"
    return float(meters),ans,route


def all_contingent_routes(law):
    # For each of the three possible first moves, directly evaluate every map
    # from six still-pending observations to either of two remaining sites.
    worlds=np.indices((17,17,17)).reshape(3,-1).T
    weight=law.flatten()
    validbit=np.where(worlds==16,0,worlds)
    finish=np.array([q.bit_count()>=2 for q in range(16)])
    pending=(0,1,2,4,8,16)
    all_matrices=[];fixed_matrices=[]
    for a in range(3):
        others=sorted(set(range(3))-{a})
        for assignment in itertools.product(others,repeat=len(pending)):
            after_a=finish[validbit[:,a]]
            order=np.full(17,others[0]);order[list(pending)]=assignment
            b=order[worlds[:,a]];c=3-a-b
            after_b=finish[validbit[:,a]|validbit[np.arange(len(b)),b]]
            counts=np.zeros((5,5));counts[0,a+1]=1.
            counts[a+1,4]=weight[after_a].sum()
            for second,third in itertools.permutations(others):
                active=(~after_a)&(b==second)
                counts[a+1,second+1]=weight[active].sum()
                counts[second+1,4]+=weight[active & after_b].sum()
                counts[second+1,third+1]+=weight[active & (~after_b)].sum()
                counts[third+1,4]+=weight[active & (~after_b)].sum()
            all_matrices.append(counts)
            if len(set(assignment))==1:fixed_matrices.append(counts)
    assert len(all_matrices)==192 and len(fixed_matrices)==6
    return np.array(all_matrices),np.array(fixed_matrices)


def compute(archive):
    law=refit(archive)
    assert np.array_equal(law,np.load(HERE/"law.npy"))
    prior=Prior(law);adaptive_matrices,fixed_matrices=all_contingent_routes(law)
    house=archive["test_house"]
    costs={p:[] for p in POLICIES};stats={p:Counter() for p in POLICIES}
    decisions=[];error=0.;diff_schedule=0;diff_first=0
    for d,truth in zip(archive["test_distance"],archive["test_mask"]):
        details=plan(d,prior)
        ax=np.sum(adaptive_matrices*d[None],axis=(1,2)).min()
        fx=np.sum(fixed_matrices*d[None],axis=(1,2)).min()
        rx=min(sum(d[i,j] for i,j in zip([0]+[n+1 for n in perm],[n+1 for n in perm]+[4])) for perm in ORDERS)
        error=max(error,abs(ax-details[-1]["adaptive"]),abs(fx-details[-1]["best_fixed"]),abs(rx-details[-1]["complete"]))
        obs={}
        for p in POLICIES:
            metres,ans,route=rollout(d,truth,details,p)
            costs[p].append(metres);stats[p][ans]+=1;stats[p][f"surveys_{len(route)}"]+=1
            if ans=="yes" and len(route)<3:stats[p]["partial_yes"]+=1
            obs[p]=[metres,ans,route]
        assert len({o[1] for o in obs.values()})==1
        diff_schedule+=obs["adaptive"][2]!=obs["best_order"][2]
        diff_first+=obs["adaptive"][2][0]!=obs["best_order"][2][0]
        decisions.append(obs)
    assert error<1e-10
    groups=sorted(set(house));rng=np.random.default_rng(20331107)
    samples=rng.integers(len(groups),size=(20000,len(groups)))
    mean={p:np.array([np.mean(np.array(c)[house==g]) for g in groups]) for p,c in costs.items()}
    deltas={}
    expected=json.loads((HERE/"results.json").read_text())
    for p in POLICIES[:-1]:
        change=mean[p]-mean["adaptive"];ci=np.quantile(change[samples].mean(1),[.025,.975])
        deltas[p]=dict(mean=float(change.mean()),ci95=ci.tolist())
        assert abs(expected["baseline_minus_adaptive"][p]["mean"]-change.mean())<1e-10
        assert np.max(abs(ci-expected["baseline_minus_adaptive"][p]["ci95"]))<1e-10
    result=dict(n_train=len(archive["train_mask"]),n_test=len(house),priors_bit_identical=True,
                maximum_independent_plan_error=error,coverage=stats,changed_order=diff_schedule,changed_first=diff_first,
                mean_m={p:float(v.mean()) for p,v in mean.items()},baseline_minus_adaptive=deltas)
    return result,decisions


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=HERE/"offline_audit.json")
    args=p.parse_args()
    result,_=compute(np.load(HERE/"anonymous_jobs.npz"))
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
