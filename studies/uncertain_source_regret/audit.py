"""Audit drift endpoints by optimizing over source probabilities instead of sorting changes."""
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('source_drift_eval',HERE/'evaluate.py')
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def lp_interval(w, observation, budget):
    # For a binary measured value the L1 distance from a [0,1] candidate
    # is already affine. Unobserved values consume none of the drift budget.
    finite=np.isfinite(observation)
    constraint=np.where(finite, 1-2*np.nan_to_num(observation),0)
    bound=budget-np.nansum(observation)
    solves=[linprog(cost,A_ub=constraint[None,:],b_ub=[bound],bounds=(0,1),method='highs',options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10}) for cost in (w,-w)]
    assert all(s.success for s in solves)
    return np.array([solves[0].fun,-solves[1].fun])


def brute(w,obs,budget):
    legal=[np.dot(w,v) for v in itertools.product((0,1),repeat=len(w))
           if sum(y!=x for y,x in zip(obs,v) if np.isfinite(y))<=budget]
    return [min(legal),max(legal)]


def run():
    rng=np.random.default_rng(30916)
    count=0
    worst=0.0
    for n in range(1,9):
        for _ in range(60):
            observed=rng.choice([0.0,1.0,np.nan],n)
            w=rng.normal(size=n)
            g=int(rng.integers(0,n+1))
            bounds=experiment.endpoints(w,observed,g)
            check=brute(w,observed,g)
            worst=max(worst,np.max(np.abs(np.array(bounds)-check)))
            count+=1
    rows=json.loads((experiment.RAYS/'measurements.json').read_text())
    sites,archive=experiment.historical(rows)
    test=sorted((r for r in rows if r['visit'] not in experiment.TRAIN and r['menu']),key=lambda r:(r['visit'],r['query']))
    checks=prefixes=0
    for i in range(0,len(test),37):
        row=test[i]
        menu=experiment.estimators(row,sites)
        tie=int(row['menu'][0]['range']>row['menu'][1]['range'])
        for (k,kernel),weights in menu.items():
            for m in range(3):
                w=weights[m,0]-weights[m,1]
                for g in (0,1,2,4):
                    for y in (archive[m],np.where(np.arange(len(sites))%3,archive[m],np.nan)):
                        direct=lp_interval(w,y,g)
                        candidate=experiment.endpoints(w,y,g)
                        worst=max(worst,np.max(np.abs(direct-candidate)))
                        checks+=1
            if k==16 and kernel=='uniform':
                for mode in ('shared','separate'):
                    cache=np.zeros(len(sites),bool)
                    expected,n=experiment.until_certified(weights,archive,1,mode,tie,cache)
                    rel=weights.max(axis=(0,1))>0
                    priority=np.abs(weights[:,0]-weights[:,1]).max(axis=0)
                    order=sorted(np.flatnonzero(rel),key=lambda j:(-priority[j],j))
                    if mode=='shared':order=[j for j in order if priority[j]>0]
                    partial=np.full(archive.shape,np.nan)
                    ans=experiment.choose(weights,partial,1,mode,tie)
                    opened=0
                    for j in order:
                        if ans[1]:break
                        partial[:,j]=archive[:,j]
                        opened+=1
                        ans=experiment.choose(weights,partial,1,mode,tie)
                    assert (ans,opened)==(expected,n)
                    prefixes+=1
    print("Maximum endpoint discrepancy:",worst,flush=True)
    assert worst<1e-9
    output={'exhaustive_small_states':count,'independent_continuous_historical_LPs':checks*2,
            'literal_sequential_read_transcripts':prefixes,'maximum_endpoint_discrepancy':float(worst)}
    (HERE/'verification.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output)
if __name__=='__main__':
    run()
