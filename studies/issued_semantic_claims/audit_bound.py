"""Exact integer inversion and exhaustive three-class finite-population coverage checks."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb


@lru_cache(maxsize=200000)
def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


@lru_cache(maxsize=None)
def interval(n, x, cal, test, eta=Fraction(1,720)):
    # The three catalog classes are issued-bad, issued-good, and unissued.
    # Under a uniform split, n conditional on n+t and x conditional on n,t,x+u
    # have the two exact tails below. No floating CDF is used.
    assert 0 <= x <= n <= cal and test >= 0 and 0 < eta < 1
    keep = []
    for t in range(test+1):
        issued = n+t
        upper = sum(choose(issued,j)*choose(cal+test-issued,cal-j)
                    for j in range(n,min(issued,cal)+1))
        if upper*eta.denominator <= choose(cal+test,cal)*eta.numerator:
            continue
        if t == 0:
            keep.append((0,0))
            continue
        def passes(u):
            # Given n and t occupied positions, choose x+u bad positions uniformly.
            below = sum(choose(n,j)*choose(t,x+u-j) for j in range(x+1))
            return below*eta.denominator > choose(n+t,x+u)*eta.numerator
        lo,hi=0,t
        while lo<hi:
            mid=(lo+hi+1)//2
            if passes(mid):lo=mid
            else:hi=mid-1
        keep.append((t,lo))
    pos=[(t,u) for t,u in keep if t]
    t,u=max(pos,key=lambda item:Fraction(item[1],item[0])) if pos else (0,0)
    return (min(v for v,_ in keep),Fraction(u,t) if t else Fraction(0),t,u)


def one_population(good,bad,blank,cal,eta):
    total=good+bad+blank
    m=total-cal
    denomin=choose(total,cal)
    miss=0; mass=0
    for x in range(min(cal,bad)+1):
        for y in range(min(cal-x,good)+1):
            z=cal-x-y
            ways=choose(bad,x)*choose(good,y)*choose(blank,z)
            if not ways:continue
            mass+=ways
            lb,ub,_,_=interval(x+y,x,cal,m,eta)
            u=bad-x; t=u+good-y
            failed=(t<lb or (t>0 and Fraction(u,t)>ub))
            if failed: miss+=ways
    assert mass==denomin
    return Fraction(miss,denomin)


def small():
    report={}
    for eta in (Fraction(1,720),Fraction(1,20),Fraction(1,10)):
        worst=Fraction(0); at=None;total=0; nonzero=0
        for n in range(3,15):
            for cal in range(1,n):
                for bad in range(n+1):
                    for good in range(n+1-bad):
                        fail=one_population(good,bad,n-bad-good,cal,eta)
                        if fail>worst:worst=fail;at=[n,cal,bad,good,n-bad-good]
                        assert fail<=2*eta
                        nonzero+=int(fail>0);total+=1
        report[str(eta)]={"catalog_sizes":[3,14],"catalog_and_cal_size_cases":total,
                          "positive_failure_cases":nonzero,"max_miss_probability":str(worst),
                          "max_miss_float":float(worst),"catalog_at_max_N_cal_bad_good_nonissue":at,
                          "union_bound":str(2*eta)}
    return report
