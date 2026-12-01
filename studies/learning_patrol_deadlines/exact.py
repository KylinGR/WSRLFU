"""Integrate chosen-action losses exactly over the finite-bank hidden service process."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import numpy as np
from actors import advance,slow_probability
from records import Bank,cells_for,dump,load
from online import H0,ENVS,STEPS,model_from
from slack import Transfer


def plan_action(name,lead,state,mask,time,source,oracle,transfer,delays):
    if name=="always_early":return 0
    if name=="always_late":return 1
    if name.startswith("slack"):
        measured="measure" in name
        d0=delays[0] if measured and mask&1 else 4.
        d1=delays[1] if measured and mask&2 else 12.
        source=transfer.predict(d0,d1,H0)
    if name in ("slack_fixed","fixed_mean"):
        v=source.conditional(lead,.5)
    elif name=="last_receipt":
        v=source.conditional(lead,float(state>0) if state else .5)
    else:
        if name=="true_optimum":v=oracle.actions(lead,state,STEPS-time)
        else:v=source.actions(lead,state,min(8 if name in ("bayes8","slack_eight","slack_eight_measure") else 1,STEPS-time))
    return int(v[1]<v[0]-1.e-9)


def forward(name,env,trained,actual,slack,delays):
    # Keys include previous receipt history and the true (hidden) current clock.
    weights={(0,0,0):.5,(0,0,1):.5};accum=np.zeros(5)
    constant=name in ("always_early","always_late","fixed_mean","slack_fixed")
    for t in range(STEPS):
        following=defaultdict(float)
        for (state,seen,h),w in weights.items():
            for l in range(len(actual.active)):
                action=plan_action(name,l,state,seen,t,trained,actual,slack,delays)
                cost=actual.c[l,h,action];paid=actual.active[l] if action else 0.
                mass=w/len(actual.active)
                accum+=mass*np.array([cost,cost-min(actual.c[l,h]),paid,1-action,1.])
                hn=1/32 if env=="old" else 1/8 if env=="new_fast_switch" else float(t==63)
                for read,prob,next_state in ((False,1-paid,advance(state)),(True,paid,1 if h else -1)):
                    if not prob:continue
                    next_seen=(seen|(1<<h)) if read and "measure" in name else seen
                    if constant:next_state=0;next_seen=0
                    for future,prob_mode in ((h,1-hn),(1-h,hn)):
                        if prob_mode:following[(next_state,next_seen,future)]+=mass*prob*prob_mode
        weights=following
        assert abs(sum(weights.values())-1.)<1e-9
    assert abs(accum[-1]-STEPS)<1e-8
    return dict(zip(("loss","pseudo_regret","timed_receipt","early"),(accum[:4]/STEPS).tolist()))


def brute_horizon(source,n):
    # No state compression: enumerate the next public lead, observed grant/no grant,
    # and the correlated next mode after each action from explicit hidden masses.
    def recurse(weights,n):
        if n==0:return 0.
        costs=[]
        for l in range(len(source.active)):
            acts=[]
            for a in (0,1):
                immediate=weights@source.c[l,:,a]
                granted=source.active[l] if a else 0.
                bins=[(weights,1-granted),
                      (np.array([1.,0.]),granted*weights[0]),(np.array([0.,1.]),granted*weights[1])]
                future=0.
                for w,prob in bins:
                    if prob:
                        after=(1-source.hazard)*w+source.hazard*w[::-1]
                        future+=prob*recurse(after,n-1)
                acts.append(immediate+future)
            costs.append(min(acts))
        return np.mean(costs)
    return float(recurse(np.array([.5,.5]),n))


def compute(native,training,out):
    train=load(training);fit=np.array(train["metrics"])
    result={};maxerr=0.
    for env in ENVS:
        b=Bank(native,"test" if env=="old" else "offgrid")
        true=model_from(b.averages(),H0 if env=="old" else 1/8)
        source=model_from(fit[cells_for(train["leads"],env!="old")],H0)
        model=Transfer(training,b.leads);native_delays=(b.lags[0],b.lags[-1])
        names=["always_early","always_late","fixed_mean","last_receipt","myopic","bayes8",
               "slack_fixed","slack_one","slack_eight","slack_eight_measure","slack_one_measure"]
        if env!="new_midpoint":names.append("true_optimum")
        tab={n:forward(n,env,source,true,model,native_delays) for n in names}
        if env!="new_midpoint":
            value=true.future(0,STEPS)/STEPS
            maxerr=max(maxerr,abs(tab["true_optimum"]["loss"]-value))
            prior=float(true.c.mean(axis=1).min(axis=1).mean())
            revealed=float(true.c.min(axis=2).mean())
            tab["exact_permission_values"]=dict(
              remember_only_paid=prior-value,
              withhold_current_regime=value-revealed,
              forbid_early=tab["always_late"]["loss"]-value,
              forbid_late=tab["always_early"]["loss"]-value,
              optimal_with_past_receipts=value,
              optimal_without_past_receipts=prior,
              model_revealed_before_dispatch=revealed)
            maxerr=max(maxerr,abs(brute_horizon(true,3)-true.future(0,3)))
        result[env]=tab
        print(env,"exact",flush=True)
    assert maxerr<1e-7,maxerr
    dump(out,dict(environments=result,max_bellman_vs_independent_error=maxerr))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("native","training","out"):p.add_argument(k,type=Path)
    a=p.parse_args();compute(a.native,a.training,a.out)
