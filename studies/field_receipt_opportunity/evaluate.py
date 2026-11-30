"""When to reserve an observation on a fixed historical quadruped route."""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
FIT={'2024-10-01-11-29-55','2024-11-02-17-10-25','2024-11-03-07-52-45','2024-11-04-10-57-34','2024-11-11-12-07-40'}
PRICES=(0,.1,.12)


def fit_policy(fit,price):
    def payoffs(group):
        return np.array([0.,*( (1+sum(r['slots'][a] is not None for r in group))/(2+len(group))-c
                                for a,c in enumerate(PRICES[1:]) )])
    def subset(age,speed,preview=None):
        for fields in [{'age':age,'speed':speed},{'age':age},{}]:
            if preview is not None:fields['preview']=preview
            subset=[r for r in fit if all(r[k]==v for k,v in fields.items())]
            if subset:return subset
        return fit
    plans={}
    for age in range(4):
        for speed in range(2):
            g=subset(age,speed)
            freq=(sum(r['preview'] for r in g)+1)/(len(g)+2)
            base=payoffs(g);a=int(base.argmax())
            by=[payoffs(subset(age,speed,z)) for z in [0,1]]
            buy=(1-freq)*max(by[0])+freq*max(by[1])-price>max(base)
            plans[age,speed]=dict(direct=a,post=[int(v.argmax()) for v in by],buy=bool(buy))
    return int(payoffs(fit).argmax()),plans


def score(records):
    fit=[r for r in records['jobs'] if r['m'] in FIT]
    test=[r for r in records['jobs'] if r['m'] not in FIT]
    assert len({r['m'] for r in fit})==len(FIT)
    summary=dict(fit_jobs=len(fit),test_jobs=len(test),test_missions=len({r['m'] for r in test}),
                 catalog=records['missions'],prices={})
    actual=[]
    for price in [0,.01,.02,.05,.10]:
        fixed,plans=fit_policy(fit,price)
        by=defaultdict(lambda:defaultdict(list))
        for r in test:
            plan=plans[r['age'],r['speed']]
            d=plan['direct']
            actions={'fixed':(fixed,False),'direct':(d,False),'forced_blind':(d,True),
                     'forced_sighted':(plan['post'][r['preview']],True),
                     'adaptive':(plan['post'][r['preview']] if plan['buy'] else d,plan['buy'])}
            vals=[0]+[int(v is not None)-c for v,c in zip(r['slots'],PRICES[1:])]
            actions['oracle']=(int(np.argmax(vals)),False)
            for name,(a,buy) in actions.items():
                receipt=None if a==0 else r['slots'][a-1]
                ok=receipt is not None
                utility=int(ok)-PRICES[a]-price*buy
                by[r['m']][name].append([utility,int(ok),int(buy),a,int(ok and receipt[2]==1)])
                if price==.01 and name=='adaptive':
                    actual.append(dict(m=r['m'],j=r['j'],slot=a,buy=buy,source=receipt))
        per={m:{n:dict(utility=float(np.mean(np.array(v)[:,0])),signed=int(sum(z[1] for z in v)),
                            buys=int(sum(z[2] for z in v)),early=sum(z[3]==1 for z in v),
                            late=sum(z[3]==2 for z in v),above=int(sum(z[4] for z in v)),
                            jobs=len(v)) for n,v in g.items()} for m,g in by.items()}
        means={n:dict(utility=float(np.mean([g[n]['utility'] for g in per.values()])),
                     **{k:sum(g[n][k] for g in per.values()) for k in ['signed','buys','early','late','above','jobs']})
               for n in next(iter(per.values()))}
        summary['prices'][str(price)]=dict(means=means,missions=per,
            effect_by_mission={m:g['adaptive']['utility']-g['direct']['utility'] for m,g in per.items()})
    return summary,actual

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('summary',type=Path);p.add_argument('calls',type=Path)
    a=p.parse_args();r,c=score(json.loads(a.data.read_bytes()))
    for dest,obj in [(a.summary,r),(a.calls,c)]:dest.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
    print(r['fit_jobs'],r['test_jobs'],r['test_missions'],r['prices']['0.01']['means'])
