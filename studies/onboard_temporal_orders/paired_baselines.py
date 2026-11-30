"""Descriptive paired comparisons against the four registered baselines. All assigned episodes retain their cost and service outcome."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from analyze import load,status,POLICIES,N,HERE
def main():
    d=load();rng=np.random.default_rng(149299);draw=rng.integers(0,N,(20000,N));out={};reason=defaultdict(Counter);by_bin=defaultdict(Counter)
    for name in POLICIES:
        for i in range(N):
            for w in range(4):
                for t in (0,1):
                    r=d[i,w,t,name]
                    if not r['service']:reason[name][r['reason']]+=1
                    if name=='selective':
                        cx=by_bin[r['config']['stratum']];cx['jobs']+=1;cx['returns']+=int(r['returned']);cx['supported']+=int(status(r)=='supported')
                        if t==w//2:
                            cx['match_returns']+=int(r['returned']);cx['match_unknown_kept_supported']+=int(r['final_memory'][1]==-1 and not r['returned'] and status(r)=='supported')
                        else:cx['mismatch_returns']+=int(r['returned'])
    for name in POLICIES[1:]:
        chunks=[];exact=Counter()
        for i in range(N):
            rows=[]
            for w in range(4):
                for t in (0,1):
                    a,b=d[i,w,t,'selective'],d[i,w,t,name]
                    rows.append([b['elapsed']-a['elapsed'],int(b['returned'])-int(a['returned']),int(status(a)=='supported')-int(status(b)=='supported')])
                    for k in ('returned','declared','final_memory','service'):exact[k]+=int(a[k]==b[k])
            chunks.append(np.mean(rows,axis=0))
        m=np.array(chunks);lo,hi=np.quantile(m[draw].mean(axis=1),[.025,.975],axis=0)
        out[name]={'identical_per_640':dict(exact),'saving_and_gain_order':['elapsed_seconds_saved','returns_avoided','supported_fraction_gain'],
                   'point':m.mean(0).tolist(),'low95':lo.tolist(),'high95':hi.tolist()}
    (HERE/'paired_baselines.json').write_text(json.dumps(dict(descriptive=True,baseline=out,fail_reasons={k:dict(v) for k,v in reason.items()},selective_by_stratum={k:dict(v) for k,v in by_bin.items()}),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
