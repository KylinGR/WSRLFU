"""Evaluate the sealed pair only after every new integration is present."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'window_belief_search'
sys.path.insert(0,str(OLD))
from records import extract,report_cost
from planning import apply
def get_raw():
    assert (HERE/'complete.json').exists()
    groups={}
    for p in sorted((HERE/'raw').glob('*/*/*/episode.json')):
        row=extract(json.loads(p.read_bytes()));key=(row['i'],row['t'],row['lead']);g=groups.setdefault(key,{});g[row.pop('name')]=row
    assert len(groups)==1920 and all(len(g)==6 for g in groups.values())
    return [groups[k] for k in sorted(groups)]
def score(raw,plans):
    out={};hist={};n=480
    weights=lambda r,p: (p if r['t'] else 1-p)/2
    rng=np.random.default_rng(1511800001);idx=np.concatenate([rng.choice(np.arange(j,n,3),size=(40000,160),replace=True) for j in range(3)],axis=1)
    for ps,strategies in plans.items():
        p=float(ps);tables={};dest={};out[ps]=dest
        for name,policy in strategies.items():
            ctr=name.rsplit('_',1)[1];bins=np.zeros(n);meta=Counter();ct=Counter()
            for tr in raw:
                row,f,a,ans=apply(tr,policy);w=weights(row,p)
                bins[row['i']]+=w*(row['time']+report_cost(row,ans,ctr))
                outcome='failure' if not row['ok'] else 'unknown' if ans<0 else 'wrong' if ans!=row['t'] else 'supported' if row['source'] and row['obs']==ans else 'unsupported'
                ct[outcome]+=1;meta[outcome]+=w;meta['first_'+f]+=w;meta['last_'+a]+=w;meta['seconds']+=w*row['time']
            tables[name]=bins;dest[name]={'loss':float(bins.mean()),'unweighted_counts':dict(ct),'weighted':{k:v/n for k,v in meta.items()}}
        diffs={}
        for ctr in ('signed','forecast'):
            for method in ('blind_side','no_side','masked_side','forced_side','pouct512','pouct4096','info_item','info_full'):
                v=tables[method+'_'+ctr]-tables['exact_'+ctr] if method!='forced_side' else tables['forced_masked_'+ctr]-tables['forced_side_'+ctr]
                diffs[method+'_'+ctr]=[float(v.mean()),*np.quantile(v[idx].mean(axis=1),[.005,.995]).tolist()]
        dest['differences_mean_q005_q995']=diffs
        for lead in (8,31):
            for front in (0,1):
                nums=np.zeros(n);denom=np.zeros(n);motion=Counter();ct=0
                for tr in raw:
                    r=tr['pass']
                    if r['front']!=front or r['lead']!=lead:continue
                    ct+=1;i=r['i'];w=weights(r,p);denom[i]+=w
                    def evalone(name):
                        actual,f,a,ans=apply(tr,strategies[name+'_signed']);return actual['time']+report_cost(actual,ans,'signed'),f,a
                    e,f,a=evalone('exact');b,fb,ab=evalone('blind_side');nums[i]+=w*(b-e);motion[(fb,ab,f,a)]+=1
                interval=np.quantile(nums[idx].sum(axis=1)/denom[idx].sum(axis=1),[.005,.995]).tolist()
                hist[ps+'/'+str(lead)+'/'+str(front)]=dict(raw_n=ct,loss_blind_minus_exact=float(nums.sum()/denom.sum()),secondary_q005_q995=interval,actions={str(k):v for k,v in motion.items()})
        change=0
        for tr in raw:
            r=tr['pass'];change+=weights(r,p)*(apply(tr,strategies['exact_signed'])[1]!=apply(tr,strategies['exact_forecast'])[1])
        dest['contracts_different_first_rate']=change/n
    return dict(estimates=out,registered_histories=hist,primary=out['0.875']['differences_mean_q005_q995']['blind_side_signed'])
if __name__=='__main__':
    raw=get_raw();plan=json.loads((OLD/'plans.json').read_bytes());out=score(raw,plan)
    (HERE/'records.json').write_text(json.dumps(raw,separators=(',',':'))+'\n');(HERE/'results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out['primary'])
