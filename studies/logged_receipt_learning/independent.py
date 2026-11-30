"""Second implementation of policy replay and the joint test; imports no primary study program."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
H=Path(__file__).resolve().parent
def main():
    get=lambda n:json.loads((H/n).read_bytes())
    records=get('test_observed_branches.json');policies=get('policy.json')['policies'];actual=get('results.json');size=144
    d={};per={}
    for name,m in policies.items():
        v=np.zeros(size);counts=Counter();success=[]
        for trial in records:
            b=trial['branches'];f=b['pass']['front'];p=m['front'].get(str(f),{});action=p.get('first','pass')
            if action=='side':
                side=b['s_pass']['side'];path='s_'+p.get('next',{}).get(str(side),'pass')
            else:side=-2;path=action
            z=b[path];y=(m['external'].get(f'{f}/{path}/{side}/{z["obs"]}',-1) if 'external' in m else m['validator'].get(str(z['obs']),-1)) if z['ok'] else -1
            outcome=('failure' if not z['ok'] else 'unknown' if y<0 else 'wrong' if y!=trial['cargo'] else 'supported' if y==z['witness']==z['obs'] else 'true_unsupported')
            counts[outcome]+=1;v[trial['i']]+=(z['seconds']+dict(failure=90,unknown=90,supported=0,wrong=180,true_unsupported=180)[outcome])/4
            success.append(outcome=='supported')
        d[name]=v;per[name]=np.array(success,dtype=bool).reshape(size,4);ref=actual['methods'][name]
        assert np.isclose(v.mean(),ref['mean_loss'],rtol=0,atol=1e-10) and all(ref['counts'].get(o,0)==n for o,n in counts.items())
    rnd=np.random.default_rng(1892100001);idx=np.concatenate([rnd.choice(np.arange(k,size,3),(30000,48)) for k in range(3)],axis=1)
    results={}
    for label,left,right in [('logged_minus_full_loss','logged_576_dp','full_576_dp'),('blind_minus_logged_loss','logged_576_blind','logged_576_dp')]:
        paired=d[left]-d[right];q=[float(paired.mean()),*np.quantile(paired[idx].mean(axis=1),[.025,.975]).tolist()]
        assert np.allclose(q,actual['formal'][label],atol=1e-10,rtol=0);results[label]=q
    lost=int((per['full_576_dp'] & ~per['logged_576_dp']).any(axis=1).sum());assert lost==actual['formal']['any_lost_support_layouts']
    out=dict(all_policies_verified=len(policies),native_worlds=len(records),disjoint_layouts=size,any_lost=lost,primary=results)
    (H/'independent.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
