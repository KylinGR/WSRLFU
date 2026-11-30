"""Sensitivity of the fixed terminal reader's first-motion certificate to false signed reads."""
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from domains import native
from independent import affine_policies,worst
from planner import LazySource
from query_order import best_worst,next_cell
def run():
    tree,cells,_=native();policies=affine_policies(tree,2);out={}
    for prior in (.5,.875):
        w=np.array([1-prior,prior]);res={}
        for cap in (90.,120.,150.,180.):
            accepted=[]
            for mask in product((0,1),repeat=4):
                opened=np.array(mask).reshape(2,2);lo=(cells*opened)@w;hi=lo+cap*((1-opened)@w)
                regret=[max(worst(policies[a],policies[b],lo,hi) for b in range(4) if a!=b) for a in range(4)]
                if min(regret)<=1.e-9:accepted.append(mask)
            assert accepted;minimum=min(sum(k) for k in accepted)
            source=LazySource(w,cells,[0.,0.],[cap,cap]);n=0
            while best_worst(tree,*source.interval())[0]>1.e-9:source.request(next_cell(tree,source));n+=1
            res[str(cap)]={'minimum':minimum,'attaining_subsets':[k for k in accepted if sum(k)==minimum],'online_order_reads':n}
        out[str(prior)]=res
    return out
if __name__=='__main__':
    out=run();print(json.dumps(out,indent=2))
