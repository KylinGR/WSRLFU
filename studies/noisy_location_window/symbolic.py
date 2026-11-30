"""Independent finite-world recursion and the two-site certificate-mass equations."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "matched_station_move"
SITES = range(2)
LAWS = {
    "uniform": np.full((4, 4), 1/16),
    "aligned": .25*np.full((4, 4), 1/16) + .75*np.eye(4)/4,
    "asymmetric": np.outer([.1, .1, .3, .5], [.55, .20, .15, .10]),
    "diagonal": np.eye(4)/4,
}
QUESTIONS = {
    "raw": (lambda a, b: (a, b), (0, 1)),
    "verdict": (lambda a, b: max(a, b) > 0, ()),
    "triage": (lambda a, b: min(2, max(a, b)), ()),
    "threshold": (lambda a, b: a+b >= 3, ()),
    "priority": (lambda a, b: (a, max(a, b) >= 2), (0,)),
}
ALPHAS = [(1, 1), (.9, .9), (.6, .9), (.9, .6), (.4, .4)]
TARIFFS = [(1,1,1,1,6), (1,2,1.5,3,20), (3,.75,2,1,6)]
RATES = [0, .025, .05, .10, .20, .35, .50, .75, 1]
EMPTY = (None, None)

def observed(state, i, y):
    return (y, state[1]) if i == 0 else (state[0], y)

class Support:
    def __init__(self, law, question):
        self.law = law
        self.answer, self.receipts = question
        self.worlds = [(a,b) for a,b in product(range(4), repeat=2) if law[a,b] > 0]

    @lru_cache(None)
    def compatible(self, state):
        return [w for w in self.worlds if all(s is None or s == x for s,x in zip(state,w))]

    @lru_cache(None)
    def settled(self, state):
        return all(state[i] is not None for i in self.receipts) and len({
            self.answer(*w) for w in self.compatible(state)
        }) == 1

    @lru_cache(None)
    def outcomes(self, state, i):
        weights = np.zeros(4)
        for w in self.compatible(state):
            weights[w[i]] += self.law[w]
        return [(x, mass/weights.sum()) for x,mass in enumerate(weights) if mass]

    def certificate_mass(self):
        assert not self.settled(EMPTY)
        return tuple(sum(prob for y,prob in self.outcomes(EMPTY, i)
                         if self.settled(observed(EMPTY, i, y))) for i in SITES)

def formula(h, alpha, tariff, p, split):
    a, b, K = tariff[:2], tariff[2:4], tariff[4]
    if split:
        L = min(K+b[0]+(1-h[0])*b[1], b[1]+(1-h[1])*(K+b[0]))
        E = a[0]+p*(alpha[0]*(1-h[0])*b[1]+(1-alpha[0])*L)
        return p*L, E
    L = min(K+b[i]+(1-h[i])*b[1-i] for i in SITES)
    def early(i):
        j = 1-i
        unresolved = min(p*(K+b[j]), a[j]+(1-alpha[j])*p*(K+b[j]))
        erased = min(p*L, a[j]+p*(alpha[j]*(1-h[j])*(K+b[i])+(1-alpha[j])*L))
        return a[i]+alpha[i]*(1-h[i])*unresolved+(1-alpha[i])*erased
    return p*L, min(early(i) for i in SITES)

def enumerate_tree(support, alpha, tariff, p, split):
    floor = (0, int(split))
    a, b, K = tariff[:2], tariff[2:4], tariff[4]

    @lru_cache(None)
    def late(state, current):
        if support.settled(state):
            return (1-current)*K/2
        return min(b[i]+abs(floor[i]-current)*K/2 + sum(
            z*late(observed(state,i,y), floor[i]) for y,z in support.outcomes(state,i))
                   for i in SITES if state[i] is None)

    @lru_cache(None)
    def early(state, attempted, force=False):
        options = [] if force else [p*late(state, 1)]
        if not support.settled(state):
            for i in SITES:
                if floor[i] or (attempted >> i) & 1:
                    continue
                seen = attempted | (1 << i)
                success = sum(z*early(observed(state,i,y), seen) for y,z in support.outcomes(state,i))
                options.append(a[i]+alpha[i]*success+(1-alpha[i])*early(state,seen))
        return min(options)

    return p*late(EMPTY, 1), early(EMPTY, 0, True)

def cp(k,n,tail):
    return [float(beta.ppf(tail,k,n-k+1)) if k else 0.,
            float(beta.ppf(1-tail,k+1,n-k)) if k<n else 1.]

def overlap_limits(c,K,least_max,high_a,low_b):
    lo = (2-least_max)*c/(K+(2-least_max)*c)
    denominator = c*(1+high_a-low_b)+(1-low_b)*K
    split_limit = c/denominator if denominator > 0 else float("inf")
    hi = min(2*c/(K+2*c), split_limit)
    return [lo,hi] if hi>lo else []

def calibration():
    fit = json.loads((SOURCE/'fit.json').read_text())
    c,K,p = [fit[k] for k in ('neutral_c','neutral_K','p')]
    paths = sorted((SOURCE/'fit_raw').glob('*.json'))
    counts = [0,0]
    for f in paths:
        row = json.loads(f.read_text())
        for i,(tag,kind) in enumerate([('A|','early_reads'),('|B','late_reads')]):
            r = row['geometries']['split'][tag][kind][0]
            assert r['side'] == i and r['turned'] and all(x in (0,1) for x in r['bits'])
            truth = [(row['config']['world'] >> (2*i+j)) & 1 for j in (0,1)]
            assert r['bits'] == truth
            counts[i] += int(1 in r['bits'])
    n=len(paths)
    h=[k/n for k in counts]
    bands=[cp(k,n,.05/4) for k in counts]
    lo_a,hi_a=bands[0]; lo_b,hi_b=bands[1]
    d=c*(1-p)
    assert p*K>d
    def reliable_margins(ha,hb):
        return [2*d-p*K, (2-max(ha,hb))*d-p*K, d-p*K,
                d-p*K+p*max(0,hb*(K+c)-ha*c)]
    bounds=np.array([reliable_margins(ha,hb) for ha,hb in product(bands[0],bands[1])])
    effects={}
    for alpha in ALPHAS:
        effects[str(alpha)]={}
        for pair,label in [(h,'fit OR'),((0,0),'raw')]:
            effects[str(alpha)][label]=[float(np.diff(formula(pair,alpha,(c,c,c,c,K),p,s))[0])
                                        for s in (False,True)]
    return {'c':c,'K':K,'p':p,'fit_layouts':n,'counts':counts,'h_fit':h,'h_joint95':bands,
            'margin_order':['colocated raw','colocated verdict','split raw','split verdict'],
            'margin_model_fit':reliable_margins(*h),
            'margin_box_bounds':np.array([bounds.min(0),bounds.max(0)]).T.tolist(),
            'exact_model_window_at_fit_h':overlap_limits(c,K,max(h),*h),
            'uniform_window_over_h_box':overlap_limits(c,K,max(lo_a,lo_b),hi_a,lo_b),
            'exact_model_window_at_generating_h':overlap_limits(c,K,.75,.75,.75),
            'known_erasure_stress':effects,
            'illustrative_fwer95_upper_corruption_zero_in_each20':1-(.05/3)**(1/20),
            'illustrative_fwer95_upper_corruption_zero_in_each80':1-(.05/3)**(1/80)}

def main():
    tally = {}
    h_all = {}
    max_error=0.
    rows = []
    for lname,law in LAWS.items():
        h_all[lname]={}
        supports = {q:Support(law,obj) for q,obj in QUESTIONS.items()}
        for q,dist in supports.items():
            h_all[lname][q]=dist.certificate_mass()
        for alpha,tariff,p in product(ALPHAS,TARIFFS,RATES):
            raw_d=[]
            for q,dist in supports.items():
                margins=[]
                for split in (False,True):
                    f = formula(h_all[lname][q],alpha,tariff,p,split)
                    exact = enumerate_tree(dist,alpha,tariff,p,split)
                    max_error=max(max_error,max(abs(a-b) for a,b in zip(f,exact)))
                    margins.append(f[1]-f[0])
                if q=='raw':
                    raw_d=margins
                signed=[raw_d[0],-margins[0],-raw_d[1],margins[1]]
                status=('strict' if min(signed)>1e-9 else
                        'boundary' if min(signed)>=-1e-9 else 'fails')
                if q != 'raw':
                    tally.setdefault(q,{}).setdefault(status,0)
                    tally[q][status]+=1
                rows.append([lname,q,*alpha,*tariff,p,*margins,status if q!='raw' else 'companion'])
    assert max_error < 1e-8
    with (HERE/'symbolic_grid.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['law','contract','alpha_A','alpha_B','a_A','a_B','b_A','b_B','K','p','co_start_minus_pass','split_start_minus_pass','with_raw'])
        writer.writerows(rows)
    results={'model_contract_conditions':len(rows),'scalar_checks':4*len(rows),'max_abs_error':max_error,
             'conditional_outcomes':tally,'h':h_all,'calibration':calibration()}
    (HERE/'symbolic_results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
