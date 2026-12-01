"""Independent policy-tree search over full weighted latent worlds, without Bellman-table aggregation."""
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import defaultdict
import hashlib,json
import numpy as np
from registry import SERVICES,SIZES,trajectory_keys
ROOT=Path(__file__).resolve().parent
def panel(split):
    cases={}
    for f in (ROOT/'native'/split).glob('*/*.json'):
        x=json.loads(f.read_bytes());key=x['layout'],x['wing'],x['root_delay'],x['side_delay'],x['side_path'],x['route']
        assert key not in cases;cases[key]=x
    return cases
def solve(cases,service,price,delta,missing):
    srcs=[(i,g,c,h0,h1,o0,o1) for i,g,c,h0,h1,o0,o1 in product(range(6),*( (0,1) for _ in range(6))) if np.prod([1-delta if h==o else delta for h,o in ((h0,o0),(h1,o1))])>0]
    mass=np.array([np.prod([1-delta if h==o else delta for h,o in ((h0,o0),(h1,o1))]) for i,g,c,h0,h1,o0,o1 in srcs])
    early,late=SERVICES[service]
    first=np.array(srcs)
    @lru_cache(None)
    def offers(branch,r,s,motor):
        time=np.zeros(len(srcs));y=np.full(len(srcs),-1,int);bad=np.zeros(len(srcs));ok=np.zeros(len(srcs))
        for n,(i,g,c,h0,h1,z0,z1) in enumerate(srcs):
            rec=cases[i,g,r,s,branch,motor];src=rec['source']
            time[n]=rec['elapsed']
            q=next((q for q in rec['receipt'] if src>=0 and q['cargo']==c and q['open']==(z0,z1)[src]),None)
            if q is None or not rec['served']:continue
            y[n]=q['y'];ok[n]=1
            bad[n]=not(q['eligible'] and y[n]==c)
        return time,y,bad,ok
    @lru_cache(None)
    def search(ids,branch,r,s,closed):
        jj=np.array(ids);w=mass[jj]/mass[jj].sum();options={}
        for motor in ('pass','wait','descend'):
            tm,y,bad,ok=offers(branch,r,s,motor);v=tm[jj]@w
            for sign in (-1,0,1):
                subset=(y[jj]==sign);myw=w[subset];kk=jj[subset]
                if not len(kk):continue
                decline=missing*sum(myw)
                sign_cost=np.dot(myw,180*bad[kk]*ok[kk]+missing*(1-ok[kk]))
                v+=decline if sign<0 else min(decline,sign_cost)
            options[motor]=float(v)
        if not branch:
            vals=np.array([cases[srcs[n][0],srcs[n][1],r,0,True,'pass']['side'] for n in ids])
            v=0.
            for observed in set(vals):
                take=vals==observed;v+=sum(w[take])*search(tuple(jj[take]),True,r,s,closed)[0]
            options['side']=v
        for j in range(2):
            if j in closed or branch and late is None:continue
            nr=r+(0 if branch else early);ns=s+(late if branch else 0);v=price
            for b in (0,1):
                take=first[jj,3+j]==b
                if any(take):v+=sum(w[take])*search(tuple(jj[take]),branch,nr,ns,tuple(sorted(closed+(j,))))[0]
            options[f'read{j}']=v
        best=min(options.values());return best,next(k for k,v in options.items() if v<best+1.e-9),options
    return search(tuple(range(len(srcs))),False,0,0,())
def verify():
    cases=panel('fit');ref=json.loads((ROOT/'fit_decisions.json').read_bytes());checks=[]
    for service,fee,d,m,action,risk in ref:
        v,a,q=solve(cases,service,fee,d,m)
        checks.append(dict(service=service,fee=fee,drift=d,omit=m,value=v,diff=v-risk,root=a,same=a==action))
    out=dict(total=len(checks),max_absolute_difference=max(abs(e['diff']) for e in checks),same_roots=sum(e['same'] for e in checks),checks=checks)
    assert out['max_absolute_difference']<1.e-8 and out['same_roots']==len(checks)
    (ROOT/'independent.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':verify()
