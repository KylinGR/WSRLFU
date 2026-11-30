from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.stats import beta
from design import H,N,TAGS,save,verify
from receipt import observed
def results():
    verify('evaluation_lock.json');assert (H/'test_complete.json').exists()
    plans=json.loads((H/'policy.json').read_bytes())['policies'];n=N['test'];costs={k:np.zeros(n) for k in plans};supports={k:np.zeros(n) for k in plans}
    stats={k:Counter() for k in plans};live=Counter();records=[]
    for i,g,c in product(range(n),(0,1),(0,1)):
        base=H/'raw/test'/f'{i:03d}'/f'{g}_{c}'
        raw={name:json.loads((base/name/'episode.json').read_bytes()) for name in (*TAGS,'online')}
        tree={k:observed(x) for k,x in raw.items() if k!='online'}
        f=tree['pass']['front'];s=tree['s_pass']['side']
        records.append(dict(i=i,wing=g,cargo=c,branches=tree))
        for name,model in plans.items():
            rule=model['front'].get(str(f),{});first=rule.get('first','pass')
            a=rule.get('next',{}).get(str(s),'pass') if first=='side' else first;tag=('s_' if first=='side' else '')+a
            row=tree[tag];obs=row['obs'];decl=(model['external'].get(f'{f}/{tag}/{s if first=="side" else -2}/{obs}',-1) if 'external' in model else model['validator'].get(str(obs),-1)) if row['ok'] else -1
            code='failure' if not row['ok'] else 'unknown' if decl<0 else 'wrong' if decl!=c else 'supported' if decl==obs==row['witness'] else 'true_unsupported'
            terminal=0 if code=='supported' else 90 if code in ('failure','unknown') else 180
            costs[name][i]+=(row['seconds']+terminal)/4;supports[name][i]+=(code=='supported')/4;v=stats[name];v[code]+=1;v['purchased_photos']+=row['views'];v['purchased_item_views']+=row['item_views'];v['side_purchase_intentions']+=first=='side';v['actual_side_photos']+=int('side' in {z['kind'] for z in raw[tag]['receipts'] if z['turned']});v['whole_seconds']+=row['whole_seconds'];v['postdecision_seconds']+=row['seconds'];v['path_'+tag]+=1
            if name=='logged_576_dp':
                target=raw[tag];re=raw['online'];live['assigned']+=1
                live['online_matches_actions']+=int(re['first']==first and re['continuation']==a and re['declared']==decl)
                live['online_matches_native']+=int(re['receipts']==target['receipts'] and re['events']==target['events'] and re['time']==target['time'])
                with np.load(base/'online/motion.npz') as x,np.load(base/tag/'motion.npz') as y:live['matches_full_motion']+=int(all(np.array_equal(x[k],y[k]) for k in ('track','carriage')))
    rng=np.random.default_rng(1892100001);idx=np.concatenate([rng.choice(np.arange(k,n,3),(30000,n//3),replace=True) for k in range(3)],axis=1)
    def interval(d):return [float(d.mean()),*np.quantile(d[idx].mean(axis=1),(.025,.975)).tolist()]
    formal={'logged_minus_full_loss':interval(costs['logged_576_dp']-costs['full_576_dp']),'blind_minus_logged_loss':interval(costs['logged_576_blind']-costs['logged_576_dp'])}
    d=supports['full_576_dp']-supports['logged_576_dp'];losses=int(np.sum(d>0));formal['support_fraction_full_minus_logged']=interval(d);formal['net_loss_layouts']=losses
    # Count ANY lost qualification per paired layout, even if offset by a gained report.
    any_lost=[]
    for i in range(n):
        discordant=False
        for rec in records[4*i:4*i+4]:
            t=rec['branches'];front=t['pass']['front'];side=t['s_pass']['side'];good=[]
            for method in ('full_576_dp','logged_576_dp'):
                m=plans[method];root=m['front'].get(str(front),{});a=root.get('first','pass')
                p=('s_'+root.get('next',{}).get(str(side),'pass')) if a=='side' else a
                z=t[p];h=z['obs'];answer=m['validator'].get(str(h),-1)
                good.append(bool(z['ok'] and answer>=0 and answer==h==z['witness']))
            discordant|=good[0] and not good[1]
        any_lost.append(discordant)
    count=sum(any_lost);formal['any_lost_support_layouts']=count;formal['any_lost_layout_upper975']=float(beta.ppf(.975,count+1,n-count)) if count<n else 1.
    formal['joint_pass']=bool(formal['logged_minus_full_loss'][2]<2 and formal['blind_minus_logged_loss'][1]>0)
    data={k:dict(mean_loss=float(costs[k].mean()),mean_supported=float(supports[k].mean()),counts=dict(v),mean_original_elapsed=v['whole_seconds']/(4*n),mean_postdecision=v['postdecision_seconds']/(4*n)) for k,v in stats.items()}
    out=dict(formal=formal,layouts=n,jobs=4*n,native_online=dict(live),methods=data,versus_logged={k:interval(v-costs['logged_576_dp']) for k,v in costs.items()})
    save(H/'results.json',out);(H/'test_observed_branches.json').write_text(json.dumps(records,separators=(',',':'))+'\n');print(json.dumps(formal))
if __name__=='__main__':results()
