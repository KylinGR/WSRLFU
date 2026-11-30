"""Audit old raw-derived survey sources and the 'first action only' stopping certificates via a generic integer program."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import ast,json,argparse
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
H=Path(__file__).resolve().parent;O=H.parent/'field_receipt_opportunity'
def main():
    res=json.loads((H/'results.json').read_bytes());fit=json.loads((H/'calibration_index.json').read_bytes());test=json.loads((H/'test_index.json').read_bytes());old=json.loads((O/'jobs.json').read_bytes())['jobs']
    historic={(v['m'],v['j']):v for v in old};gold={};missing=0
    for t in fit+test:
        z=historic[t['m'],t['j']];assert t['age']==z['age'] and t['speed']==z['speed'] and t['status']==z['preview']
        for a,key in enumerate(t['keys']):
            v=z['slots'][a];expected=None if v is None else f"{t['m']}/{v[0]}/{v[1]}"
            assert key==expected
            if key is not None:gold[key]=v[2]
            else:missing+=1
    counts={}
    for name,m in res['methods'].items():
        n=0
        for r,t in zip(m['transcripts'],test):
            assert (r[0],r[1])==(t['m'],t['j'])
            route=r[3];k=t['keys'][0 if route=='early' else 1] if route!='none' else None
            assert r[4]==(gold[k] if k else -1);n+=1
        counts[name]=n
    checks=0
    @lru_cache(None)
    def roots_at(base,remaining,patterns,groups):
        nonlocal checks
        b=np.asarray(base);u=np.asarray(remaining);X=np.asarray(patterns,dtype=int).reshape((len(groups),len(remaining)));R=len(groups)
        if not u.any():return tuple([groups[int(np.argmax(b))]])
        winners=set()
        for i in range(R):
            # 'min t' where t >= utility(rival)-utility(i)+tie preference, simultaneously for every rival.
            mat=np.c_[100*(X-X[i]),-np.ones(R)]
            upper=b[i]-b-(np.arange(R)<i).astype(int)
            out=milp(c=np.r_[np.zeros(len(u)),1.],bounds=Bounds(np.r_[np.zeros(len(u)),-np.inf],np.r_[u,np.inf]),integrality=np.r_[np.ones(len(u)),0],constraints=LinearConstraint(mat,-np.inf,upper))
            assert out.success
            checks+=1
            if out.fun<.5:winners.add(groups[i])
        return tuple(sorted(winners))
    def construct(age,speed,stage):
        basis=next(r for r in ([x for x in fit if x['age']==age and x['speed']==speed],[x for x in fit if x['age']==age],fit) if r)
        if stage is not None:basis=[x for x in basis if x['status']==stage]
        labels=['none','early','late'];routes=[(i,i) for i in range(3)];groups=labels.copy()
        if stage is None:
            for q in product(range(3),repeat=2):
                if q[0]!=q[1]:routes.append(q);groups.append('preview')
        cols={};const=[0]*len(routes);fees=(0,10,12)
        for j in basis:
            for row,q in enumerate(routes):
                a=q[j['status']];const[row]-=fees[a]+int(row>=3)
                if a and j['keys'][a-1]:
                    key=j['keys'][a-1];cols.setdefault(key,[0]*len(routes))[row]=1
        pats=tuple(dict.fromkeys(tuple(x) for x in cols.values()))
        def possible(seen):
            b=np.asarray(const).copy();rem=np.zeros(len(pats),int)
            for k,w in cols.items():
                if k in seen:b+=100*np.asarray(w)*gold[k]
                else:rem[pats.index(tuple(w))]+=1
            X=np.asarray(pats,dtype=int).T if pats else np.empty((len(routes),0),int)
            return roots_at(tuple(b),tuple(rem),tuple(X.ravel()),tuple(groups))
        return possible
    stops=0;prefixes=0
    for name in ('shared_ordered','shared_adaptive'):
        for raw,by_status in res['methods'][name]['cold_model_receipts'].items():
            age,speed=ast.literal_eval(raw);pre=construct(age,speed,None)
            for status,v in by_status.items():
                seen=set()
                for key in v['root_keys']:
                    assert len(pre(seen))>1;seen.add(key);prefixes+=1
                assert pre(seen)==(v['root'],);stops+=1
                if v['root']=='preview':
                    q=construct(age,speed,int(status))
                    for key in v['post_keys']:
                        assert len(q(seen))>1;seen.add(key);prefixes+=1
                    assert q(seen)==(v['terminal'],);stops+=1
    a=dict(legacy_jobs_reconstructed=len(fit)+len(test),separate_bound_receipts_verified=counts,generic_MILPs_solved=checks,
        unique_integer_states=roots_at.cache_info().currsize,certified_stops=stops,nonterminal_prefixes=prefixes,missing_physical_gate_pairs=missing)
    (H/'independent_audit.json').write_text(json.dumps(a,indent=2,sort_keys=True)+'\n');print(a)
if __name__=='__main__':main()
