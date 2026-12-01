import json,resource,sys,time
from model import CONFIG,generate,quantities,join,given,rollout
import numpy as np
from piecewise import exact
from general import solve
from independent import affine_policies,worst
import independent
from functools import partial
import warnings
from scipy.optimize import linprog as scipy_linprog
# Set the same native HiGHS thread count in the imported LP reference and the MIP.
independent.linprog=partial(scipy_linprog,options={'threads':1})
warnings.filterwarnings('ignore',message='Unrecognized options detected:.*threads')

def native():
    from domains import native as native_panel
    from planner import Arc
    graph,cells,_=native_panel();sets=[('native_full',graph,[0,0],[90,90]),('native_narrow',graph,[0,0],[11.25,11.25])]
    # Previously tested interior-counterexample with two genuinely adaptive roots.
    g=[[Arc('a1',0.,(1.,)),Arc('a2',.5,(0.,))],
       [Arc('b1',.2,(.5,)),Arc('b2',.24,(.42,))],
       [Arc('a',0.,(0.,),((1.,0),)),Arc('b',0.,(0.,),((1.,1),))]]
    sets.append(('interior_fixture',g,[0],[1]))
    out={}
    for label,gr,lo,hi in sets:
        plans=affine_policies(gr,len(lo));errs=[];values=[]
        for a in range(len(gr[-1])):
            for b in range(len(gr[-1])):
                if a==b:continue
                ref=worst(plans[a],plans[b],np.array(lo),np.array(hi));res=solve(gr,a,b,lo,hi); assert res['status']==0;errs.append(abs(res['gap']-ref));values.append([a,b,ref,res['gap']]);
        assert max(errs)<1e-7
        out[label]=dict(comparisons=len(errs),max_error=max(errs),details=values)
    return out

def run(idx,method):
    if method=='native':return native()
    model=generate(idx);fs,gs,w,b=model;D=max(gs)+1; theta=np.random.default_rng(97031+idx).uniform(0,1,D);n,nn=quantities(idx);base=dict(policies_per_root=str(n),nodes=nn,reachable=len(gs),archive_groups=int(D));start=time.perf_counter();
    if method=='structured':
        out=exact(model);eligible=[r for r,x in enumerate(out['gaps']) if x<=1e-8];policy=min(eligible) if eligible else None;out['certified']=eligible;out['realized_plan']=None
        if policy is not None:
            paths=rollout(model,policy,theta);out['realized_plan']=dict(upfront_reads=0,after_arrival_per_cold_job=1,complete_archive_reads=int(D),site_executions=len(paths),actions_including_first_and_terminal=list(np.bincount(paths).astype(int)))
    elif method=='milp':
        g=join(model);out=dict(solutions=[solve(g,a,1-a,np.zeros(D),np.ones(D)) for a in range(2)])
    elif method=='normal':
        g=join(model);pp=affine_policies(g,D);assert [len(z) for z in pp]==[n,n];out=dict(gaps=[worst(pp[a],pp[1-a],np.zeros(D),np.ones(D)) for a in range(2)])
    elif method=='full_dp':
        val=given(model,theta);out=dict(full_values=val.tolist(),reads=int(D),action=int(np.argmin(val)))
    else:raise ValueError(method)
    elapsed=time.perf_counter()-start;return dict(**base,method=method,seconds=elapsed,process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**out)

if __name__=='__main__':
    print(json.dumps(run(int(sys.argv[1]),sys.argv[2]),default=lambda o:o.item()))
