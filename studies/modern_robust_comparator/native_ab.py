"""Compile a two-state, observation-blind dispatch problem for the authors' full AB-HSVI entrypoint."""
from pathlib import Path
import re
import sys
import time
import numpy as np


def ab_solve(repo,tmp,reward):
    sys.path.insert(0,str(repo))
    import AB_HSVI
    K,n=reward.shape
    def header(names):return f'{len(names)}, ['+', '.join(names)+']'
    fields=[header(['dispatch','done']),header([f'env{i}' for i in range(n)]),header([f'plan{i}' for i in range(K)]),
            header(['same']),header([f'r{i}' for i in range(K)])]
    fields.extend('['+', '.join(f'{x:.14f}' for x in reward[:,i])+']' for i in range(n))
    fields+=['# Transition function (s,a,s -> p)','0,*,1 -> 1','1,*,1 -> 1',
             '# Observation function (a,s,o -> p)','*,0,0 -> 1','*,1,0 -> 1','# Reward function (s,a -> r)']
    fields+=[f'0,{j} -> r{j}' for j in range(K)]
    fields+=['1,* -> 0','# Initial beliefs (s -> p)','0 -> 1','1 -> 0']
    model=tmp/'author_model.txt';model.write_text('\n'.join(fields)+'\n')
    out=tmp/'author_result.txt';start=time.perf_counter()
    AB_HSVI.AB_HSVI(str(model),.5,1e-5,str(out))
    duration=time.perf_counter()-start
    result=out.read_text()
    lean=result.split('Agent policy:')[0].strip().splitlines()
    value=float(lean[-1].split()[0])
    bracket=[float(s) for s in lean[-3].split()[1:4]]
    policy=np.zeros(K)
    for i,prob in re.findall(r'Deterministic policy v\d+_a(\d+) --> ([\d.e-]+)',result):
        policy[int(i)]+=float(prob)
    assert abs(sum(policy)-1)<2e-5
    policy/=sum(policy)
    return policy,{'value':value,'reported_final_lower_upper_gap':bracket,'seconds':duration,
                   'observation_symbols':1,'decision_actions':K,'post_rounding_weight_sum':float(sum(policy))}
