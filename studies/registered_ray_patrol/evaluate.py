"""Fit only on preregistered prior revisit pairs; score fresh and historic statements separately."""
from pathlib import Path
import collections,itertools,json
import numpy as np
from source import write

ROOT=Path(__file__).resolve().parent
TRAIN={'office1-2','corridor1-2','home1-2'}
NAMES=['old','early','late','uniform','nearest','archive','fitted','oracle']
LABEL={'1':'return','0':'unknown','-1':'through'}

def category(p,g):
    if not p:return 'withheld'
    if not g:return 'emitted_unverified'
    return 'correct' if p==g else 'wrong'

def key(a,m):return (a['prior'][m],int(a['range']>=2.5))
def archive_key(a,m):return (bool(a['prior'][m]),a['agreement'][m],-a['mismatch'],-a['range'],-a['station'])
def probability(rows):
    counts=collections.Counter(rows);d=len(rows)+2
    return dict(correct=(counts['correct']+1)/d,wrong=(counts['wrong']+1)/d,coverage=(len(rows)-counts['withheld']+1)/d)
def fit(rows,m):
    banks={k:[] for k in itertools.product([-1,0,1],[0,1])};archive={i:[] for i in [-1,0,1]}
    for r in rows:
        if not r['menu'] or r['visit'] not in TRAIN:continue
        ref=r['current'][m];v=r['old'][m];archive[v].append(category(v,ref))
        for a in r['menu']:banks[key(a,m)].append(category(a['paid'][m],ref))
    return {k:probability(v) for k,v in banks.items()},{k:probability(v) for k,v in archive.items()}

def choose(r,m,bank):
    a=r['menu'];ref=r['current'][m]
    fallback=lambda j:archive_key(a[j],m)
    def utility(j):
        p=bank[key(a[j],m)]
        return p['correct']-p['wrong'],fallback(j)
    def oracle(j):
        state=category(a[j]['paid'][m],ref)
        return int(state=='correct')-int(state=='wrong'),fallback(j)
    return dict(old=[(-1,1)],early=[(0,1)],late=[(1,1)],uniform=[(0,.5),(1,.5)],nearest=[(min(range(2),key=lambda j:a[j]['range']),1)],archive=[(max(range(2),key=fallback),1)],fitted=[(max(range(2),key=utility),1)],oracle=[(max(range(2),key=oracle),1)])

def summarize(rows,m,bank,oldbank):
    counts={name:collections.Counter() for name in NAMES};expected={name:collections.Counter() for name in NAMES};oldnow=collections.Counter();diagnostic=collections.Counter();ds=[];ts=[];oldby=collections.Counter()
    determinate_sites=collections.Counter();rows_good=[r for r in rows if r['menu']];target_stratum=collections.Counter(r['stratum'] for r in rows_good)
    for r in rows_good:
        curr=r['current'][m];old=r['old'][m];oldnow[f'{old}/{curr}']+=1
        ds.append(r['separation_m']);ts.append(r['separation_s'])
        picks=choose(r,m,bank)
        corrects=[category(a['paid'][m],curr)=='correct' for a in r['menu']]
        paid=[a['paid'][m] for a in r['menu']]
        unique=sum(corrects)==1
        opposite=bool(old and curr and old!=curr)
        diagnostic['one_correct']+=unique;diagnostic['opposite']+=opposite
        for name,choice in picks.items():
            for j,weight in choice:
                if j<0:val=old;p=oldbank[old]
                else:
                    a=r['menu'][j];val=a['paid'][m];p=bank[key(a,m)]
                    diagnostic['one_correct_'+name]+=weight*(unique and corrects[j])
                    diagnostic['opposite_correct_'+name]+=weight*(opposite and corrects[j])
                    diagnostic['late_'+name]+=weight*j
                outcome=category(val,curr);counts[name][outcome]+=weight
                if curr:
                    counts[name]['reference_determinate']+=weight
                for k in ('correct','wrong','coverage'):expected[name][k]+=weight*p[k]
                if j>=0 and a['prior'][m]:
                    determinate_sites['older_determinate']+=weight if name=='uniform' else 0
                    if name=='uniform':
                        determinate_sites['fresh_determinate']+=weight*bool(val)
                        determinate_sites['matched_value']+=weight*bool(val==a['prior'][m])
                        determinate_sites['opposite_value']+=weight*bool(val and val!=a['prior'][m])
    result={}
    n=len(rows_good)
    for name in NAMES:
        c=counts[name];corr,wrong,unresolved,held=[c[k] for k in ('correct','wrong','emitted_unverified','withheld')]
        issued=corr+wrong+unresolved;judged=corr+wrong
        rate=lambda x:x/n if n else None
        result[name]=dict(correct=corr,contradicted=wrong,emitted_unverified=unresolved,withheld=held,issued_rate=rate(issued),corroborated_rate=rate(corr),contradicted_rate=rate(wrong),conditional_accuracy=corr/judged if judged else None,judged_fraction_of_issued=judged/issued if issued else None,net=rate(corr-wrong),calibration_predicted={k:rate(expected[name][k]) for k in ('coverage','correct','wrong')})
    return dict(total=len(rows),legal=n,eligible_strata=dict(target_stratum),old_now=dict(oldnow),separation_m_median=float(np.median(ds)) if ds else None,separation_s_median=float(np.median(ts)) if ts else None,uniform_pairs_with_old_receipt_equivalent_count=dict(determinate_sites),diagnostic=dict(diagnostic),policy=result)

def main():
    rows=json.loads((ROOT/'measurements.json').read_text())
    results={}
    for m,k in enumerate(['main','tight','wide']):
        bank,oldbank=fit(rows,m)
        train=[r for r in rows if r['visit'] in TRAIN];test=[r for r in rows if r['visit'] not in TRAIN]
        visits=sorted({r['visit'] for r in test});by={s:summarize([r for r in test if r['visit']==s],m,bank,oldbank) for s in visits}
        valid=[v for v in by.values() if v['legal']]
        macro={n:np.mean([v['policy'][n]['net'] for v in valid]).item() for n in NAMES} if valid else {}
        results[k]=dict(calibration=summarize(train,m,bank,oldbank),test=summarize(test,m,bank,oldbank),test_per_visit=by,macro_over_nonempty_heldout_visits=macro,fit={str(k):v for k,v in bank.items()},fit_archived={str(k):v for k,v in oldbank.items()})
    joint=collections.Counter()
    for r in rows:
        if r['visit'] in TRAIN or not r['menu']:continue
        signs=list(zip(r['old'],r['current']))
        if all(a!=0 and b==-a for a,b in signs) and len(set(signs))==1:joint[r['visit']]+=1
    results['opposite_all_margins']=dict(joint)
    write(ROOT/'results.json',results)
if __name__=='__main__':main()
