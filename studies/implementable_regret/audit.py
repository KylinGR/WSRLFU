"""Adapt the existing independent full latent-world solver solely to two separate source priors."""
from functools import lru_cache
from itertools import product
from collections import Counter
import json,hashlib
import numpy as np
from engine import ROOT,PREV,SHIFTS,CONDITIONS,CORNERS,coord,SERVICES,coef_at
from independent import panel
def solve(cases,service,price,delta,missing):
    srcs=[(i,g,c,h0,h1,o0,o1) for i,g,c,h0,h1,o0,o1 in product(range(6),*( (0,1) for _ in range(6))) if ((1-delta[0] if h0==o0 else delta[0])*(1-delta[1] if h1==o1 else delta[1]))>0]
    mass=np.array([((1-delta[0] if h0==o0 else delta[0])*(1-delta[1] if h1==o1 else delta[1])) for i,g,c,h0,h1,o0,o1 in srcs])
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

def run():
    frozen=json.loads((ROOT/'frozen_policies.json').read_text()); cases=panel('fit');checks=Counter();errors=[];gaps=[];max_support=0
    for service,fee in CONDITIONS:
        z=frozen[f'{service}/{fee}'];pool=z['policies'];ref={}
        def raw(x):
            xy=coord(x)
            if xy not in ref:
                v,a,act=solve(cases,service,fee,xy,90);ref[xy]={'*':v,**act}
            return ref[xy]
        for a,h in z['hulls'].items():
            for x in SHIFTS:
                approx=min(coef_at(pool[i]['coef'],x) for i in h['active']);err=abs(approx-raw(x)[a]);errors.append(err);checks['hull_values_vs_full_latent_DP']+=1
        for a,g in z['games'].items():
            last=g['trace'][-1];adv=np.array(last['adversary']);mean=adv@CORNERS;lb=raw(mean)[a]-adv@np.array([raw(v)['*'] for v in CORNERS]);mix=sum(r['p']*np.array(pool[r['id']]['coef']) for r in g['support']);upper=max(coef_at(mix,v)-raw(v)['*'] for v in CORNERS);gaps.append(upper-lb);errors.extend([abs(g['value']-upper),abs(g['value']-lb)]);max_support=max(max_support,len(g['support']));checks['independent_primal_dual_sandwiches']+=1
            for atom in g['support']:
                if a!='*':assert pool[atom['id']]['root']==a
                errors.append(abs(coef_at(pool[atom['id']]['coef'],mean)-raw(mean)[a]))
        checks['distinct_full_latent_game_oracles']+=len(ref)
    assert max(errors)<1e-7 and max(gaps)<1e-7
    out=dict(checks=checks,maximum_absolute_loss_difference=max(errors),largest_primal_dual_gap=max(gaps),largest_deployed_support=max_support,training_policy_sha256=hashlib.sha256((ROOT/'frozen_policies.json').read_bytes()).hexdigest());(ROOT/'audit.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(out)
if __name__=='__main__':run()
