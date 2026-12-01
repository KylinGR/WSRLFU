"""Entrypoint calling the unchanged KAPS author API in its Python 3.13 environment."""
import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('mode',choices=('maintenance','menu','history'));p.add_argument('model',type=Path);p.add_argument('output',type=Path);p.add_argument('--limit',type=float,default=45.);p.add_argument('--max-k',type=int,default=4);a=p.parse_args()
    sys.path.insert(0,str(a.repo))
    from src.environments.mdp import Family,MarkovDecisionProcess
    from src.algorithm.multi_policy_solver import MultiPolicySolver
    if a.mode=='maintenance':
        from src.environments.maintenance import create_parametric_maintenance_family
        family=create_parametric_maintenance_family()
    else:
        if a.mode=='menu':
            data=np.load(a.model);cost=data['cost']
            S,A=2,cost.shape[0]
            P=np.zeros((4,S,A,S));P[:,:,:,1]=1
            R=np.zeros_like(P);R[:,0,:,1]=-cost.T
            disc=.9
        else:
            data=np.load(a.model);P,R=data['P'],data['R'];disc=float(data['gamma'])
        init=np.zeros(P.shape[1]);init[0]=1
        family=Family([MarkovDecisionProcess(p,r,init,disc) for p,r in zip(P,R)])
    then=time.perf_counter();family.compute_vstar_values()
    solver=MultiPolicySolver(1,a.max_k,time_limit_per_node=a.limit,time_out_per_k=a.limit)
    out={}
    for k,(partition,policies,regret,bound,runtime) in solver.solve(family).items():
        realized=np.array([[m.evaluate_policy(pol) for m in family.mdps] for pol in policies])
        out[int(k)]={'partition':{str(i):[int(j) for j in v] for i,v in (partition.items() if isinstance(partition,dict) else enumerate(partition))},
                     'policies':[[int(x) for x in pol] for pol in policies],'regret':float(regret),'bound':float(bound),
                     'native_seconds':float(runtime),'measured_values':realized.tolist()}
    res={'results':out,'total_seconds':time.perf_counter()-then,'states':family.n_states,'actions':family.n_actions,'model_count':len(family.mdps)}
    a.output.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
