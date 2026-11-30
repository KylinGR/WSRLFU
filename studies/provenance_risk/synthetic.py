"""Exchangeable finite-bag and arbitrary switching-curve controls; no learned physical data."""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement,product
import json
from pathlib import Path

from risk import cut_level,events,group_entrance,group_events

HERE=Path(__file__).resolve().parent
GRID=(0.,.5,.85,.97,float('inf'))
TRUE=(0.,0.,2.,2.)
DECOY=(3.,3.,5.,5.)

def iou(a,b):
    area=lambda c:max(0,c[2]-c[0])*max(0,c[3]-c[1])
    overlap=(max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]))
    inter=area(overlap)
    return inter/(area(a)+area(b)-inter)

def ground(atom,bought,gold):
    name,view,cat,box,score=atom
    if view not in bought:return False
    annotations=gold[view]
    if annotations is None:return None
    return any(gcat==cat and iou(gbox,box)>=.5 for gcat,gbox in annotations)

def design(kind):
    has=kind!='absent'
    gs={v:([('target',TRUE)] if has else []) for v in 'AB'}
    a0=(('A0','A','target',TRUE,.95) if kind in ('clean','nuisance') else
        ('A0','A','target',DECOY,.74 if kind=='shifted' else .35))
    cand=[a0]
    if kind=='nuisance':cand.append(('A1','A','uncited-object',DECOY,.94))
    if has:cand.append(('B0','B','target',TRUE,.995))
    return gs,cand

def decision(candidates,acquired,q,threshold):
    accepted=[a for a in candidates if a[1] in acquired and a[4]>=threshold]
    usable=[a for a in accepted if a[2]=='target' and (q=='route' or a[1]=='A')]
    return accepted,usable[0] if usable else None

def decode(kind):
    gold,atoms=design(kind);levels=[];issued=[];licensed_count=[]
    for level in GRID:
        ev=[];n=m=0
        for h,q in product((('A',),('B',),('A','B')),('route','at_A')):
            accepted,a=decision(atoms,h,q,level)
            truth=bool(gold['A']) if q=='at_A' else any(gold.values())
            claims=[] if a is None else [dict(truth_ok=truth,proof_ok=ground(a,h,gold))]
            raw_bad=[ground(x,h,gold) is not True for x in accepted]
            flags=events(claims,raw_bad)
            assert flags[-1]==any(raw_bad) # independent inventory here is sufficient for true inference
            assert not flags[0] or flags[1]
            assert not flags[1] or flags[2]
            ev.append(flags);n+=a is not None;m+=a is not None and not flags[1]
        levels.append(ev);issued.append(n);licensed_count.append(m)
    return group_events(levels),[[any(e[t] for e in row) for t in range(3)] for row in levels],issued,licensed_count

def strict_gap():
    kinds=['clean']*55+['nuisance']*26+['shifted']*15+['absent']*4
    data={k:decode(k) for k in set(kinds)}
    labels=('truth_only','actual_citation','raw_inventory')
    report={}
    for t,name in enumerate(labels):
        chosen=[];bad=Counter()
        count=valid=0
        for i,k in enumerate(kinds):
            cut=cut_level([data[x][0][t] for j,x in enumerate(kinds) if j!=i],.1,len(GRID)-1)
            chosen.append(cut)
            for j in range(3):bad[j]+=int(data[k][1][cut][j])
            count+=data[k][2][cut];valid+=data[k][3][cut]
        report[name]={'leave_one_out_cut_levels':dict(Counter(chosen)),'units':len(kinds),
                      'unit_error_counts_truth_licensed_raw':[bad[i] for i in range(3)],
                      'published_out_of_600_queries':count,'licensed_published':valid}
    assert [list(report[n]['leave_one_out_cut_levels']) for n in labels]==[[0],[2],[3]]
    return report

def switching():
    # First-ID witness after pruning by score; accepted lists are genuinely nested.
    atoms=[('a','A','target',TRUE,.51),('b','A','target',DECOY,.77),('c','A','target',TRUE,.95)]
    bad=[]
    for cut in (0,.6,.8,float('inf')):
        accepted,a=decision(atoms,('A',),'route',cut)
        bad.append(a is not None and not ground(a,('A',),{'A':[('target',TRUE)]}))
    assert bad==[False,True,False,False]
    # Complete 20-element exchangeable bag with n=19 training units on each leave-one-out trial.
    cases=[bad]*10+[[True,False,False,False]]*10
    out={}
    for name,make in [('first_safe',lambda x:x.index(False)),('whole_safe_suffix',group_entrance)]:
        wrong=0
        for i,z in enumerate(cases):
            level=cut_level([make(y) for j,y in enumerate(cases) if i!=j],.05,3)
            wrong+=z[level]
        out[name]=wrong/len(cases)
    assert out=={'first_safe':.5,'whole_safe_suffix':0}
    return {'witness_switch_bad_by_level':bad,'test_unit_failure_at_nominal_five_percent':out}

def property_checks():
    masks=[(*bits,False) for bits in product((False,True),repeat=3)]
    scores=[group_entrance(z) for z in masks]
    groups=checks=0
    # Reuse integer bags. Exchangeability means permutations of a fixed finite bag have identical risk.
    @cache
    def getcut(cal,alpha):
        return cut_level(cal,alpha,3)
    for m in range(2,8):
        for ix in combinations_with_replacement(range(len(masks)),m):
            groups+=1
            for a in (Fraction(1,20),Fraction(1,5),Fraction(1,3),Fraction(1,2)):
                wrong=0
                for i,j in enumerate(ix):
                    cal=tuple(sorted(scores[k] for z,k in enumerate(ix) if z!=i))
                    q=getcut(cal,a)
                    wrong+=any(masks[j][q:])
                assert Fraction(wrong,m)<=a
                checks+=1
    assert cut_level([0]*18,.05,3)==3 and cut_level([0]*19,.05,3)==0
    assert events([{'truth_ok':True,'proof_ok':None}])==(False,True,True)
    assert events([{'truth_ok':None,'proof_ok':True}])==(True,True,True)
    a=('a','A','target',TRUE,.9)
    assert ground(a,('B',),{'A':[('target',TRUE)]}) is False
    assert ground(a,('A',),{'A':None}) is None
    # A non-detection cannot certify a negative unless the relevant views are exhaustively checked.
    gold_compatible=({'A':False,'B':False},{'A':False,'B':True})
    assert {any(w.values()) for w in gold_compatible}=={False,True}
    # Auditing only the old policy path supplies no uniform guarantee over changing actions.
    old=[False,False];new=[True,False]
    cut=cut_level([group_entrance(old)]*19,.05,1)
    assert cut==0 and new[cut]
    return {'all_unordered_unit_bags':groups,'separate_distribution_risk_checks':checks,
            'fallback_18_vs_19_zero_score_calibration_houses_at_95percent':[3,0],
            'uncovered_chosen_route_failure_probability':1.}

if __name__=='__main__':
    result={'strict_gap':strict_gap(),'switching':switching(),'properties':property_checks()}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
