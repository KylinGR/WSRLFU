"""Offline check of every reported deployed-policy price, outcome and layout interval, plus fresh exact belief planning."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,gzip,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parent
H=ROOT/'studies/window_belief_search' if (ROOT/'studies/window_belief_search').exists() else ROOT
A=('pass','wait','descend');R=('unknown','carton','drum')
def read(n):
    p=H/n
    if p.exists():return json.loads(p.read_bytes())
    return json.loads(gzip.decompress((H/'public'/(n+'.gz')).read_bytes()))
def loss(r,y,ctr):
    if not r['ok'] or y<0:return 90
    return 180*int(y!=r['t'] or (ctr=='signed' and (not r['source'] or r['obs']!=y)))
def replay(row,tab):
    root=row['pass'];prefix=f"{root['lead']}/{root['front']}";a=tab.get(prefix,'pass');side=(a=='side')
    if side:
        prefix+='/side/'+str(row['s_pass']['side']);a=tab.get(prefix,'pass')
    z=row[('s_' if side else '')+a];y=R.index(tab.get(prefix+'/'+a+'/'+str(z['obs']),'unknown'))-1
    return z,y,('side' if side else a),a
def solve(individuals,prior,ctr,reference):
    policies={}
    def w(row):return prior if row['pass']['t'] else 1-prior
    def group(collection,fn):
        g=defaultdict(list)
        for tree in collection:g[fn(tree)].append(tree)
        return g
    def back(subset,path):
        total=sum(map(w,subset));z={}
        if len(path) in (4,6) and path[-2]!='side':
            tag=('s_' if len(path)==6 else '')+path[-2]
            for label,y in zip(R,(-1,0,1)):z[label]=sum(w(x)*loss(x[tag],y,ctr) for x in subset)/total
        else:
            moved=len(path)==4
            for a in A+(() if moved else ('side',)):
                side=a=='side';tag='s_pass' if side else ('s_' if moved else '')+a
                cost=sum(w(x)*(x[tag]['sw'] if side else x[tag]['time']-x[tag]['t0']-(x[tag]['sw'] if moved else 0.)) for x in subset)/total
                for sym,part in group(subset,lambda x:x[tag]['side' if side else 'obs']).items():
                    cost+=sum(map(w,part))/total*back(part,(*path,a,sym))
                z[a]=cost
        choose=min(z,key=z.get);name='/'.join(map(str,path));saved=reference[name]
        if not math.isclose(z[choose],z[saved],rel_tol=0.,abs_tol=1e-9):raise ValueError(('suboptimal calibrated action',name,saved,z))
        policies[name]=saved;return z[choose]
    for history,part in group(individuals,lambda t:(t['pass']['lead'],t['pass']['front'])).items():back(part,history)
    return policies
def run():
    plans=read('plans.json');fit=read('fit_records.json');test=read('test_records.json');est=read('results.json')['estimates']
    assert len(fit)==144 and len(test)==288
    for p,policies in plans.items():
        prior=float(p);stats=est[p];prices={}
        for ctr in ('signed','forecast'):
            fresh=solve(fit,prior,ctr,policies['exact_'+ctr]);assert fresh==policies['exact_'+ctr],(p,ctr)
        for name,rule in policies.items():
            ctr=name.rsplit('_',1)[-1];by=defaultdict(float);counts=Counter();meta=Counter()
            for tree in test:
                row,y,f,a=replay(tree,rule);w=(prior if row['t'] else 1-prior)/2
                by[row['i']]+=w*(row['time']+loss(row,y,ctr))
                cat=('motor_core_failure' if not row['ok'] else 'unknown' if y<0 else 'wrong' if y!=row['t'] else 'correct_supported' if row['source'] and row['obs']==y else 'correct_unsupported')
                counts[cat]+=1;meta[cat]+=w;meta['first_'+f]+=w;meta['last_'+a]+=w;meta['seconds']+=w*row['time']
            prices[name]=np.array([by[i] for i in range(72)])
            assert math.isclose(prices[name].mean(),stats[name]['loss'],abs_tol=1e-9)
            assert dict(counts)==stats[name]['unweighted_counts']
            for k,v in meta.items():assert math.isclose(v/72,stats[name]['weighted'][k],abs_tol=1e-9)
        rng=np.random.default_rng(1511400001);idx=np.concatenate([rng.choice(np.arange(k,72,3),size=(20000,24),replace=True) for k in range(3)],axis=1)
        for name,r in stats['contrast'].items():
            ctr=name.rsplit('_',1)[-1]
            d=prices['forced_masked_'+ctr]-prices['forced_side_'+ctr] if name.startswith('same_motion') else prices[name]-prices['exact_'+ctr]
            assert np.allclose([d.mean(),*np.quantile(d[idx].mean(axis=1),[.025,.975])],[r['mean'],r['q025'],r['q975']],rtol=0,atol=1e-9)
        for ctr in ('signed','forecast'):
            z=sum(((prior if tree['pass']['t'] else 1-prior)/2)*min(r['time']+min(loss(r,a,ctr) for a in (-1,0,1)) for r in tree.values()) for tree in test)/72
            assert math.isclose(z,stats['clairvoyant_'+ctr],abs_tol=1e-9)
        print('prior',p,'signed direct-minus-adaptive',stats['contrast']['no_side_signed'],'masked-same-motion-minus-adaptive',stats['contrast']['same_motion_image_value_signed'])
    print('Independent exact policies and every deployed price, outcome, paired interval and clairvoyant envelope agree.')
if __name__=='__main__':run()
