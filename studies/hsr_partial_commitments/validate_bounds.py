"""Finite stress test of the analytic score-box enclosure, including equal scores."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
from fields import OPEN,outer_set

def check():
    rng=np.random.default_rng(20261201);summary=Counter()
    for n in (1,2,3,4,5):
        for _ in range(40):
            xy=rng.integers(0,4,size=(n,2))*.05
            far=np.sqrt(np.sum((xy[:,None]-xy[None,:])**2,axis=-1))>=.10
            low=rng.integers(0,8,size=n)*.04
            high=low+rng.integers(0,6,size=n)*.04
            choices=[np.unique([l,(l+h)/2,h]) for l,h in zip(low,high)]
            points=list(product(*choices)); possible=[]
            for vals in points:
                j=min(range(n),key=lambda i:(vals[i],i))
                distinct=[vals[i] for i in range(n) if far[j,i]]
                conf=vals[j]+.20*max(0.,.15-(min(distinct)-vals[j])) if distinct else vals[j]
                possible.append((j,conf))
            thresholds=sorted({0.,.10,.22,.5,*(s for _,s in possible)})
            for cut in thresholds:
                decisions={j if score<=cut else OPEN for j,score in possible}
                asserted=set(outer_set(low,high,far,cut));assert decisions<=asserted
                summary['boxes_with_cutoff']+=1;summary['fine_decisions_verified']+=len(possible)
                summary['enclosure_exact_on_grid']+=int(decisions==asserted)
            summary['boxes']+=1
    return summary

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(check(),sort_keys=True,indent=2)+'\n')
