"""Independent cold reproduction of the single 480-layout primary contrast without any simulator."""
from pathlib import Path
import json,gzip,sys,math
import numpy as np
ROOT=Path(__file__).resolve().parent
if (ROOT/'studies').exists():
    HERE=ROOT/'studies/window_image_confirmation';OLD=ROOT/'studies/window_belief_search'
    import reproduce_belief as orig
else:
    HERE=ROOT;OLD=ROOT.parent/'window_belief_search';sys.path.insert(0,str(OLD))
    import reproduce_belief as orig
def run():
    filename=HERE/'records.json'
    raw=json.loads(filename.read_bytes() if filename.exists() else gzip.decompress((HERE/'public/records.json.gz').read_bytes()))
    plans=json.loads((OLD/'plans.json').read_bytes());expected=json.loads((HERE/'results.json').read_bytes())
    assert len(raw)==480*4
    rng=np.random.default_rng(1511800001);idx=np.concatenate([rng.choice(np.arange(j,480,3),size=(40000,160),replace=True) for j in range(3)],axis=1)
    for ps,pp in plans.items():
        prices={};psig=float(ps)
        for name,policy in pp.items():
            ctr=name.rsplit('_',1)[1];cost=np.zeros(480);rawcounts={};counts={}
            for tr in raw:
                z,y,first,last=orig.replay(tr,policy);w=(psig if z['t'] else 1-psig)/2
                cost[z['i']]+=w*(z['time']+orig.loss(z,y,ctr))
                cat='failure' if not z['ok'] else 'unknown' if y<0 else 'wrong' if y!=z['t'] else 'supported' if z['source'] and z['obs']==y else 'unsupported'
                rawcounts[cat]=rawcounts.get(cat,0)+1
                for k,x in [(cat,w),('first_'+first,w),('last_'+last,w),('seconds',w*z['time'])]:counts[k]=counts.get(k,0)+x
            prices[name]=cost;spec=expected['estimates'][ps][name];assert math.isclose(spec['loss'],cost.mean(),abs_tol=1e-9)
            assert rawcounts==spec['unweighted_counts']
            for k,v in counts.items():assert math.isclose(v/480,spec['weighted'][k],abs_tol=1e-9)
        for n,v in expected['estimates'][ps]['differences_mean_q005_q995'].items():
            ctr=n.rsplit('_',1)[1]
            d=prices['forced_masked_'+ctr]-prices[n] if n.startswith('forced_side') else prices[n]-prices['exact_'+ctr]
            calc=[d.mean(),*np.quantile(d[idx].mean(axis=1),(.005,.995))]
            assert np.allclose(calc,v,rtol=0.,atol=1e-9),(n,calc,v)
    print('480 independent paired layouts: blind continuation minus image-conditioned signed control, mean and 99% interval',expected['primary'])
    print('All secondary policy losses, outcomes and layout intervals agree.')
if __name__=='__main__':run()
