"""Post-score exact random-split audit of each method's own target on a fixed finite catalog."""
from collections import Counter
from fractions import Fraction
from math import ceil,comb
import json
from pathlib import Path
import argparse

def exact(scores,n,alpha):
    N=len(scores);m=N-n
    counts=Counter(scores)
    total=comb(N,n)
    k=ceil((n+1)*(1-alpha))
    hist=Counter()
    if k>n:return {'expected_test_fraction':0.,'always_abstain':True}
    smaller=0
    for level,same in sorted(counts.items()):
        greater=N-smaller-same
        # Select nh units with scores > cut, ne exactly equal and nl below.
        # The kth training score is level iff nl<k<=n-nh.
        for nh in range(min(n-k,greater)+1):
            for nl in range(max(0,n-nh-same),min(smaller,k-1,n-nh)+1):
                ne=n-nh-nl
                if ne>same:continue
                ways=comb(greater,nh)*comb(smaller,nl)*comb(same,ne)
                hist[greater-nh]+=ways
        smaller+=same
    assert sum(hist.values())==total
    def quantile(tau):
        acc=0
        for c,v in sorted(hist.items()):
            acc+=v
            if acc>=tau*total:return c
        raise AssertionError()
    avg=Fraction(sum(c*v for c,v in hist.items()),total*m)
    bound=Fraction(n+1-k,n+1)
    assert avg<=bound
    return {'expected_test_fraction':float(avg),'rank_upper':float(bound),
            'central95_test_error_counts_of_91':[quantile(Fraction(25,1000)),quantile(Fraction(975,1000))],
            'p_test_fraction_exceeds_nominal':sum(v for c,v in hist.items() if Fraction(c,m)>alpha)/total,
            'number_of_possible_splits':str(total),'n':n,'test_size':m,'k':k}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scores',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    matrix=list(json.loads(a.scores.read_bytes()).values())
    assert len(matrix)==182
    out={str(float(alpha)):{name:exact([row[i] for row in matrix],91,alpha)
             for i,name in enumerate(('truth_only','provenance','raw_joint'))}
             for alpha in (Fraction(5,100),Fraction(1,10),Fraction(1,5))}
    a.destination.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
