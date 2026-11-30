"""Post-evaluation stress envelope for a bounded number of altered visits in a finite batch."""
from fractions import Fraction
from itertools import combinations,product
import json
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom
from evaluate_routes import assess,load,scores

HERE=Path(__file__).resolve().parent


def guarded_rank(n,m,a,cal_changes,target_changes,delta=.05):
    allowance=a-target_changes
    if allowance<0:return n+1
    for r in range(n,0,-1):
        if hypergeom.cdf(r-1,n+m,n,allowance+r)<=delta:
            return min(n+1,n+1-r+cal_changes)
    return n+1


def check_rank():
    for n in range(1,5):
        for v in product(range(3),repeat=n):
            for j in range(n):
                for new_value in range(3):
                    alt=list(v);alt[j]=new_value
                    for k in range(1,n):
                        assert sorted(alt)[k]>=sorted(v)[k-1]


def run():
    check_rank()
    cal=load('calibration');test=load('test')
    arr=sorted(scores(row,'context')[1] for row in cal)
    z=np.array([scores(row,'context')[1] for row in test])
    result={}
    for label,b,c in [('registered_clean',0,0),('one_each',1,1),('about_one_percent',3,4)]:
        k=guarded_rank(len(cal),len(test),18,b,c);cut=arr[k-1] if k<=len(arr) else 1001
        t,_,_=assess(test,'context',cut,'adaptive')
        result[label]=dict(changed_calibration_visits=b,changed_test_visits=c,guarded_rank=k,observed_unchanged_data_cutoff=cut,
                           intact_supported=t.get('supported',0),intact_bad_visits=int((z>cut).sum()),
                           intact_published=t['jobs']-t['abstain'])
    (HERE/'drift_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':run()
