"""Finite-batch risk and exact expected supported service on a fixed, randomized visit catalog."""
from fractions import Fraction
from itertools import combinations
from math import ceil, floor
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import hypergeom

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'learned_view_evidence'))
import evaluate as observer


def choose_rank(n,m,alpha,delta):
    allowed=floor(m*alpha)
    for r in range(n,0,-1):
        cutoff=float(hypergeom.cdf(r-1,n+m,n,allowed+r))
        if cutoff<=delta:
            return n+1-r,cutoff
    return n+1,0.


def job_lifetimes(rows,channel):
    levels=[];verified=[]
    for row in rows:
        s=row['channels'][channel]['sign'];g=row['channels'][channel]['grade']
        for cat in range(3):
            for order in observer.ORDERS:
                life=1000;ans=3
                for j in order:
                    if s[j][cat]<0:
                        life=-1;ans=None;break
                    life=min(life,g[j][cat])
                    if s[j][cat]:
                        ans=j;break
                levels.append(life)
                verified.append(observer.check(row,cat,order,ans)=='supported')
    return np.array(levels).reshape(-1,6),np.array(verified).reshape(-1,6)


def expected(rowscores,proofscores,lives,valid,n,k):
    # For each potential target u, exclude u's own score from the sampling urn.
    total=len(rowscores)
    def pcut(threshold):
        successes=np.searchsorted(np.sort(rowscores),threshold,side='right')-(rowscores[:,None]<=threshold)
        return hypergeom.sf(k-1,total-1,successes,n)
    p=pcut(lives)
    return dict(supported_per_assigned=float((p*valid).mean()),
                issued_per_assigned=float(p.mean()),
                bad_visit_fraction=float(pcut((proofscores-1)[:,None]).mean()))


def check():
    for n,m in ((3,3),(3,4),(4,3)):
        N=n+m
        distinct=np.arange(N)
        collapsed=distinct//2
        jobs=collapsed[:,None]+np.array([[-1,0]])
        verified=jobs%2==0
        for k in range(1,n+1):
            vals=[];worst=[]
            for A in combinations(range(N),n):
                a=list(A);t=[x for x in range(N) if x not in a]
                q=sorted(collapsed[a])[k-1];rawq=sorted(distinct[a])[k-1]
                vals.append([((jobs[t]>=q)*verified[t]).mean(),(jobs[t]>=q).mean(),(collapsed[t]>q).mean()])
                worst.append((distinct[t]>rawq).sum())
            got=expected(collapsed,collapsed,jobs,verified,n,k)
            assert np.allclose(list(got.values()),np.mean(vals,axis=0))
            for limit in range(m):
                r=n+1-k
                assert abs(float(hypergeom.cdf(r-1,N,n,limit+r))-np.mean(np.array(worst)>limit))<1e-12


def analyze():
    cal=observer.load('calibration');test=observer.load('test');rows=cal+test
    n,m=len(cal),len(test);alpha=Fraction(1,20);delta=.05
    kmax,pmax=choose_rank(n,m,alpha,delta)
    choices={'marginal':ceil((n+1)*(1-alpha)),'batch95':kmax}
    out={'n':n,'m':m,'alpha':float(alpha),'delta':delta,'tolerated_bad_visits':floor(m*alpha),
         'ranks':choices,'worst_case_batch_exceedance_probability':pmax,'observers':{}}
    for ch in observer.CHANNELS:
        scores=np.array([observer.entrance(x,ch) for x in rows]);lives,valid=job_lifetimes(rows,ch);out['observers'][ch]={}
        for i,loss in enumerate(observer.RISKS):
            by={}
            for policy,k in choices.items():
                q=int(np.sort(scores[:n,i])[k-1]) if k<=n else 1001
                reads=observer.counts(test,ch,q,'priority')[0]['total']
                r=n+1-k
                bound=float(hypergeom.cdf(r-1,n+m,n,floor(m*alpha)+r)) if r else 0.
                by[policy]=dict(cutoff=q,rank=k,tail_bound_for_calibrated_loss=bound,
                    observed_bad_provenance_visits=int((scores[n:,1]>q).sum()),
                    observed_bad_target_visits=int((scores[n:,i]>q).sum()),
                    observed_supported=reads.get('supported',0),observed_published=reads.get('reported',0),
                    observed_multiread_supported=reads.get('supported_after_two_plus',0),
                    across_all_random_splits=expected(scores[:,i],scores[:,1],lives,valid,n,k))
            out['observers'][ch][loss]=by
    return out


if __name__=='__main__':
    check()
    result=analyze()
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['ranks'])
    print(result['observers']['context']['provenance'])
