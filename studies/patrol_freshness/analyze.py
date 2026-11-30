"""Prespecified paired layout evaluation and bitemporal reporting."""
import json
from pathlib import Path
import numpy as np
from logic import QUERIES, POLICIES, report, decide, answer, possible
from collect import check

HERE=Path(__file__).resolve().parent
M=('seconds','complete','wrong_then','wrong_now','unknown_then','unknown_now','unsupported_now',
   'bought_return','transport_legs','failed_service','loss')
def bits(records):
    return tuple(records[-1]['bits']) if records else (-1,-1)

def summarize(path, query, policy, config):
    old=bits(path['old']);flags=bits(path['flags']);new=bits(path['fresh'])
    past,now=answer(policy,query,old,flags,new) if path['dispatch'] else (-1,-1)
    then=tuple((config['old']>>i)&1 for i in range(2))
    cur=tuple(((config['command'] if config['touch'] & (1<<i) else config['old'])>>i)&1 for i in range(2))
    credible={report(w,query) for w in possible(old,flags) if all(k<0 or k==w[i] for i,k in enumerate(new))}
    gold_then=report(then,query);gold_now=report(cur,query)
    complete=bool(path['service'] and (past,now)==(gold_then,gold_now))
    return (path['elapsed'],complete,past!=-1 and past!=gold_then,now!=-1 and now!=gold_now,
            past==-1,now==-1,now!=-1 and credible!={now},path['returning'],
            sum(e['event'].endswith('transport_end') for e in path['events']),
            not path['service'],path['elapsed']+120*(not complete))

def main():
    check()
    js=sorted((HERE/'test_raw').glob('*.json'));assert len(js)==128
    vals=np.zeros((128,len(QUERIES),len(POLICIES),len(M)))
    matched=0
    active={}
    for i,j in enumerate(js):
        entry=json.loads(j.read_bytes());c=entry['config'];rows=entry['rows'];p=rows['pass']
        old=bits(p['old']);f=bits(p['flags'])
        for qi,q in enumerate(QUERIES):
            for pi,policy in enumerate(POLICIES):
                request=bool(p['dispatch'] and decide(policy,q,old,f))
                r=rows['return' if request else 'pass']
                vals[i,qi,pi]=summarize(r,q,policy,c)
        for name in ('selective','dependency_change'):
            r=rows[name];expected='return' if r['returning'] else 'pass';base=rows[expected]
            assert all(r[k]==base[k] for k in ('events','old','fresh','flags','elapsed','service','facility','dispatch','returning'))
            q=c['active_query']
            assert bool(r['returning'])==bool(p['dispatch'] and decide(name,q,old,f))
            active.setdefault(name,[]).append(summarize(r,q,name,c))
            matched+=1
    def idx(p): return POLICIES.index(p)
    assert np.array_equal(vals[:,:,idx('selective')],vals[:,:,idx('enumerated')])
    assert np.array_equal(vals[:,:2,idx('selective')],vals[:,:2,idx('dependency_change')])
    model=vals.mean(axis=1)
    rng=np.random.default_rng(1397697351)
    draws=rng.integers(128,size=(20000,128))
    def eff(a,b,m,mask=None):
        k=M.index(m); deltas=vals[:,:,idx(a),k]-vals[:,:,idx(b),k]
        if mask is not None:deltas=deltas[:,mask]
        x=deltas.mean(axis=1); n=x[draws].mean(axis=1)
        return dict(mean=float(x.mean()),simultaneous95=np.quantile(n,[.0125,.9875]).tolist())
    effects=dict(complete_selective_minus_keep=eff('selective','keep_old','complete'),
                 elapsed_dependency_minus_selective=eff('dependency_change','selective','seconds'))
    table={p:{m:float(model[:,j,k].mean()) for k,m in enumerate(M)} for j,p in enumerate(POLICIES)}
    ans=dict(layouts=128,queries_per_layout=4,active_missions=matched,branch_probes=256,
             policy_replays=128*4*len(POLICIES),estimands=effects,
             joint_pass=all(v['simultaneous95'][0]>0 for v in effects.values()),policies=table,
             active={p:dict(zip(M,np.mean(v,axis=0).tolist())) for p,v in active.items()},
             raw_dependency_equal=True,enumeration_equal=True,
             by_query={q:{p:dict(zip(M,vals[:,k,j].mean(axis=0).tolist()))
                       for j,p in enumerate(POLICIES)} for k,q in enumerate(QUERIES)})
    (HERE/'results.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
    print(json.dumps(effects),ans['joint_pass'])
if __name__=='__main__':main()
