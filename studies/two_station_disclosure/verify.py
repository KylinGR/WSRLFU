"""Re-score sealed controllers by raw ticket, and check the joint-law counterexamples."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import numpy as np
from run import P,DATA,TRAIN,OBS,SHIFTS,CORNERS

def execute(t,obs,g):
    h='root';seen=[];late=False
    while t[h] in ('E','L'):
        a=t[h];v=obs[a=='L'];seen.append(v);late|=a=='L';h+='/'+a+'/'+str(v)
    y=int(t[h]);assert not y or y in seen
    return y,len(seen),late

def main():
    d=json.loads((P/'frozen.json').read_bytes());res=json.loads((P/'results.json').read_bytes())
    all_rows=json.loads(DATA.read_bytes())
    sources=[r for r in all_rows if r['menu'] and r['visit'] not in TRAIN]
    fit=[r for r in all_rows if r['menu'] and r['visit'] in TRAIN]
    maxerr=0.;checks=0
    def rescore(rows,policy,s,f,lam):
        raw=Counter()
        for r in rows:
            a,b=(v['paid'][0] for v in r['menu'])
            for le,ll in product(range(2),repeat=2):
                obs=[2 if le else a,2 if ll else b]
                out,n,late=execute(policy,obs,r['current'][0]);p=(s[0] if le else 1-s[0])*(s[1] if ll else 1-s[1])/len(rows)
                loss=1 if not out or not r['current'][0] else 0 if out==r['current'][0] else 2
                raw['loss']+=p*(f*n+lam*late*r['separation_s']+loss)
                raw['second_read']+=p*(n==2);raw['reads']+=p*n
        return raw
    for f,lam in product((.05,.25,.5),(0,.01)):
        name=str((f,lam));s=d[name];source=res['results'][name]['all']['policies']
        for j,x in enumerate(SHIFTS):
            for method in ('one_station','minimax','early_late','both','(0.25, 0.25)'):
                val=Counter()
                for item in s['controls'][method]:
                    for k,v in rescore(sources,item['policy'],x,f,lam).items():val[k]+=item['p']*v
                for k,v in val.items():
                    maxerr=max(maxerr,abs(source[method][k][j]-v));checks+=1
        for item in s['full']['mix']:
            vec=np.array([rescore(fit,item['policy'],x,f,lam)['loss'] for x in CORNERS]);mid=rescore(fit,item['policy'],(.17,.32),f,lam)['loss'];w=np.array([(.34 if a else .66)*(.64 if b else .36) for a,b in CORNERS]);maxerr=max(maxerr,abs(vec@w-mid))
    assert maxerr<1e-9
    # Both joint priors have the same mean (.25,.25). Mix costs at vertices,
    # since under a vertex x the chance both independent packets vanish is x0*x1.
    both=np.array([x*y for x,y in CORNERS]);fallback=.07
    costs=dict(diagonal=float(np.mean(both[[0,3]])),anti_diagonal=float(np.mean(both[[1,2]])),product_mean=.25**2,flat=fallback)
    assert costs['diagonal']>fallback>costs['anti_diagonal']
    # Two independent draws with the same unknown rate p. A charges exactly one loss,
    # B charges when the first packet is lost. Difference p-2p^2 has an interior peak.
    reused={str(x):2*x*(1-x)-x for x in (0.,.25,.5)}
    assert list(reused.values())==[0,.125,0]
    out={'metrics_checked':checks,'max_error':maxerr,'joint_prior_fixture':costs,'reused_rate_fixture':reused,
         'frozen_sha256':sha256((P/'frozen.json').read_bytes()).hexdigest(),'results_sha256':sha256((P/'results.json').read_bytes()).hexdigest()}
    (P/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
