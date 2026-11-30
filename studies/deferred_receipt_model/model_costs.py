"""Reproducible annotation economics and timing on the exact native calibration graph."""
from itertools import product
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from planner import LazySource,choose,exact
from domains import native
from query_order import best_worst,next_cell
HERE=Path(__file__).resolve().parent

def median_call(f, n):
    f()
    times=[]
    for _ in range(n):
        t=perf_counter();f();times.append((perf_counter()-t)*1000)
    return float(np.median(times))

def main():
    g,c,_=native();r={}
    for prior in [.5,.875]:
        w=np.array([1-prior,prior])
        cert=[]
        for tup in product((0,1),repeat=4):
            mask=np.array(tup).reshape(2,2)
            lo=(c*mask)@w;hi=lo+90*(1-mask)@w
            qlo=exact(g,lo)[-1];qhi=exact(g,hi)[-1]
            if all(qlo[j]>=qhi[3]-1e-9 for j in range(3)):
                cert.append(tup)
        nmin=min(map(sum,cert))
        def make():return LazySource(w,c,[0.,0.],[90.,90.])
        def full():
            s=make()
            for j in range(2):
                s.request(j);s.request(j)
            return exact(g,s.lower)[0][-1]
        def elicitation():
            s=make()
            while True:
                risk,action=best_worst(g,*s.interval())
                if risk<=1e-9:return action
                s.request(next_cell(g,s))
        warm=make()
        for j in range(2):warm.request(j);warm.request(j)
        mature=c@w
        details={'eager_build_and_dp_ms':median_call(full,101),
                 'complete_aggregate_exact_dp_ms':median_call(lambda:exact(g,mature),201),
                 'three_knot_cold_ms':median_call(elicitation,11),
                 'same_solver_all_rows_known_ms':median_call(lambda:best_worst(g,*warm.interval()),31),
                 'ordinary_lazy_cold_ms':median_call(lambda:choose(g,make(),'absolute'),31)}
        saved=4-(1 if prior==.875 else 2)
        details['model_row_cost_ms_needed_for_cold_economic_break_even_vs_eager']=max(0.,details['three_knot_cold_ms']-details['eager_build_and_dp_ms'])/saved
        r[str(prior)]={'minimum_rows_with_separate_root_bounds':nmin,'ordinary_minimizers':[x for x in cert if sum(x)==nmin],
                       'timing_ms':details}
    (HERE/'model_costs.json').write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(r)
if __name__=='__main__':main()
