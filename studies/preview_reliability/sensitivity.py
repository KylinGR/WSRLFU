"""Plan on a finite distribution of measured physical branches, then evaluate another."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

BASIC = ('pass','wait','descend')
ANSWERS = (-1, 0, 1)


def charge(row, answer, signed, missing):
    if not row['ok'] or answer == -1:
        return missing
    right = row['t'] == answer
    if signed:
        right = right and row['source'] and row['obs'] == answer
    return 0 if right else 180


def actions(worlds, prefix, signed, missing):
    """For each terminal read choose the same report in all data-indistinguishable worlds."""
    choices = []
    for a in BASIC:
        groups = defaultdict(list)
        t = 0.
        for w, tree in worlds:
            r = tree[prefix + a]
            groups[r['obs']].append((w, r))
            t += w*r['time']
        mapping = {}
        for obs, group in groups.items():
            costs = [sum(w*charge(row, val, signed, missing) for w,row in group) for val in ANSWERS]
            k = min(range(len(costs)),key=costs.__getitem__)
            mapping[obs] = ANSWERS[k]
            t += costs[k]
        choices.append((t, a, mapping))
    return min(choices, key=lambda v:v[0])


def split_roots(bank, prior):
    roots = defaultdict(list)
    for tree in bank:
        r=tree['pass']
        roots[r['lead'],r['front']].append((prior if r['t']==1 else 1-prior,tree))
    return roots


def plan(bank, prior, signed, miss, error):
    plans = {}
    fit_risks = {}
    for key, worlds in split_roots(bank,prior).items():
        direct=actions(worlds,'',signed,miss)
        blind=actions(worlds,'s_',signed,miss)
        side={}
        for message in (0,1):
            group=[]
            for w,tree in worlds:
                latent=tree['s_pass']['side']
                prob=1-error if message==latent else error
                if prob>0:group.append((w*prob,tree))
            side[message]=actions(group,'s_',signed,miss) if group else (0.,'pass',{})
        total=sum(x[0] for x in side.values())
        plans[key]=(direct,blind,side,total<direct[0]-1e-8)
        fit_risks[key]=(direct[0],blind[0],total,sum(w for w,t in worlds))
    return plans,fit_risks


def score(bank, policy, prior, signed, miss, error):
    groups={}
    for key,worlds in split_roots(bank,prior).items():
        direct,blind,side,buy=policy[key]
        n=sum(w for w,t in worlds)
        stats=dict(direct=0.,blind=0.,side=0.,adaptive=0.,look=float(buy))
        def loss(tree,prefix,rule):
            _,a,answers=rule
            r=tree[prefix+a]
            return r['time'] + charge(r,answers.get(r['obs'],-1),signed,miss)
        for w,tree in worlds:
            wd=w/n
            ld=loss(tree,'',direct);lb=loss(tree,'s_',blind)
            z=tree['s_pass']['side']
            ls=(1-error)*loss(tree,'s_',side[z])+error*loss(tree,'s_',side[1-z])
            for name,val in [('direct',ld),('blind',lb),('side',ls),('adaptive',ls if buy else ld)]:
                stats[name]+=wd*val
        groups['/'.join(map(str,key))]=dict(stats,weight=n)
    n=sum(x['weight'] for x in groups.values())
    means={name:sum(v[name]*v['weight'] for v in groups.values())/n for name in ['direct','blind','side','adaptive','look']}
    return dict(whole=means,history=groups)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--test',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    fit=json.loads(args.fit.read_bytes())
    evaluation=json.loads(args.test.read_bytes()) if args.test else fit
    results={}
    for prior in [.5,.875]:
        for signed in [False,True]:
            for miss in [15,30,60,90]:
                previous={}
                for e in [0,.1,.2,.3,.4,.5]:
                    pol,risks=plan(fit,prior,signed,miss,e)
                    for h,(direct,blind,sighted,weight) in risks.items():
                        assert sighted+1e-7>=previous.get(h,0.)
                        assert sighted<=blind+1e-7
                        previous[h]=sighted
                        if e==.5:
                            assert abs(sighted-blind)<1e-7
                    metrics=score(evaluation,pol,prior,signed,miss,e)
                    if e==.5:
                        assert abs(metrics['whole']['blind']-metrics['whole']['side'])<1e-7
                    key=f'{prior}/{int(signed)}/{miss}/{e}'
                    results[key]=metrics
    args.out.write_text(json.dumps(results,sort_keys=True,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
