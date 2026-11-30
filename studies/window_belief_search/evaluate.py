"""Paired layout inference. Compare whole trajectories; never resample the four worlds as independent."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
from records import bank,report_cost
from planning import apply,get_roots,solve
HERE=Path(__file__).resolve().parent
def summarise(raw,plans,ci=False):
    results={}
    for pstr,strategies in plans.items():
        prior=float(pstr);tables={};results[pstr]={}
        for name,policy in strategies.items():
            ctr=name.rsplit('_',1)[1];cost=[];meta=Counter();cats=Counter();total_weight=0
            for tree in raw:
                r,first,act,answer=apply(tree,policy)
                w=(prior if r['t'] else 1-prior)/2;total_weight+=w
                miss=report_cost(r,answer,ctr);cost.append((r['i'],w*(r['time']+miss)))
                st='motor_core_failure' if not r['ok'] else 'unknown' if answer<0 else 'wrong' if answer!=r['t'] else 'correct_supported' if r['source'] and r['obs']==answer else 'correct_unsupported'
                meta[st]+=w;meta['seconds']+=w*r['time'];meta['first_'+first]+=w;meta['last_'+act]+=w;cats[st]+=1
            per=defaultdict(float)
            for i,v in cost:per[i]+=v
            arr=np.asarray([per[i] for i in sorted(per)])
            tables[name]=arr;results[pstr][name]=dict(loss=float(arr.mean()),weighted={k:v/total_weight for k,v in sorted(meta.items())},unweighted_counts=dict(cats))
        diffs={};n=len(arr)
        if ci:
            rng=np.random.default_rng(1511400001)
            ix=np.concatenate([rng.choice(np.arange(j,n,3),size=(20000,len(np.arange(j,n,3))),replace=True) for j in range(3)],axis=1)
        for ctr in ('signed','forecast'):
            for method in ('no_side','blind_side','pouct512','pouct4096','info_item','info_full','exposure','masked_side','forced_masked','forced_side'):
                diff=tables[method+'_'+ctr]-tables['exact_'+ctr]
                d={'mean':float(diff.mean())}
                if ci:d.update(q025=float(np.quantile(diff[ix].mean(axis=1),.025)),q975=float(np.quantile(diff[ix].mean(axis=1),.975)))
                diffs[method+'_'+ctr]=d
            # Enforce the identical side motion in BOTH arms; exact later reports use only delivered symbols.
            masked=tables['forced_masked_'+ctr]-tables['forced_side_'+ctr]
            diffs['same_motion_image_value_'+ctr]={'mean':float(masked.mean())}
            if ci:
                diffs['same_motion_image_value_'+ctr].update(q025=float(np.quantile(masked[ix].mean(axis=1),.025)),q975=float(np.quantile(masked[ix].mean(axis=1),.975)))
            oracle=[]
            for tree in raw:
                row=tree['pass'];w=(prior if row['t'] else 1-prior)/2
                oracle.append(w*min(r['time']+min(report_cost(r,ans,ctr) for ans in (-1,0,1)) for r in tree.values()))
            results[pstr]['clairvoyant_'+ctr]=sum(oracle)/n
        inconsistent=0;total=0;dec=Counter()
        for tree in raw:
            r=tree['pass'];w=(prior if r['t'] else 1-prior)/2
            s=apply(tree,strategies['exact_signed'])[1];t=apply(tree,strategies['exact_forecast'])[1]
            inconsistent+=w*(s!=t);total+=w;dec[s+'__'+t]+=w
        results[pstr]['contrast']=diffs
        results[pstr]['same_front_contract_difference']={'rate':inconsistent/total,'actions_signed_forecast':{k:v/total for k,v in dec.items()}}
    return results
if __name__=='__main__':
    raw=bank('test',72);plans=json.loads((HERE/'plans.json').read_bytes())
    out=summarise(raw,plans,True);conditional={}
    for p in (.875,.5):
        for ctr in ('signed','forecast'):
            _,details=solve(get_roots(raw,p,ctr),'exact')
            conditional[f'{p}_{ctr}']={k:v for k,v in details.items() if len(k.split('/'))==2}
    (HERE/'test_records.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')
    (HERE/'results.json').write_text(json.dumps(dict(estimates=out,descriptive_oracle_on_test=conditional),indent=2,sort_keys=True)+'\n')
