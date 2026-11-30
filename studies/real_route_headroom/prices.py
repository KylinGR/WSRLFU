"""Refit no weights. Solve the training-model decision tree, and score its actions on audited route records."""
from functools import lru_cache
from itertools import product
from math import prod
from collections import defaultdict
import numpy as np
from diagnose import load,write,KEYS,PATHS,ORDERS,eligible,proofs,viewsets
STATES=list(product('NUP',repeat=3))
SENSORS=tuple(KEYS)
FIXED=('LRM','RLM','LM','RM','M','LR','RL','L','R')
TARIFFS=((2,12),(0,12),(8,12),(2,6),(2,18))
METHODS=('exact_training_model','fitted_fixed_order','query_blind_first','coverage','randomized_first_then_exact','clairvoyant')
def solver(fit,meters,travel,defer):
    j=np.array(fit['joint']);tokens=np.array(STATES);contexts=fit['contexts'];mass=j.sum(axis=1)/j.sum()
    @lru_cache(None)
    def actions(q,ctx,h,allowed):
        state=dict(h);need=proofs(q,[state.get(t,'U') for t in KEYS],state)
        proof=need[0] if need else ()
        risk=20*(1-prod(fit['cert_ok'][state[t]] for t in proof)) if proof else float('inf')
        terminal='submit' if risk<=defer else 'defer'
        prices={terminal:min(risk,defer)}
        if 'M' in state:return prices
        w=j[contexts.index(ctx)].copy()
        for k,x in h:w*=tokens[:,KEYS.index(k)]==x
        w/=w.sum()
        avail=[k for k in KEYS if k not in state]
        if allowed!='*':avail=[k for k in allowed if k in avail][:1]
        for k in avail:
            value=1+travel*meters*(k=='M')
            for z in 'NUP':
                queued=tuple(sorted((*h,(k,z))))
                value+=float(w[tokens[:,KEYS.index(k)]==z].sum())*min(actions(q,ctx,queued,allowed).values())
            prices[k]=value
        return prices
    def best(d):return min(d,key=d.get)
    @lru_cache(None)
    def fixed(q):return min(FIXED,key=lambda f:sum(p*min(actions(q,c,(),f).values()) for c,p in zip(contexts,mass)))
    @lru_cache(None)
    def blind(ctx):return min(('defer',*KEYS),key=lambda a:sum(actions(q,ctx,(),'*')[a] for q in ORDERS))
    def choose(q,c,h,policy):
        st=tuple(sorted(h.items()));a=actions(q,c,st,fixed(q) if policy=='fitted_fixed_order' else '*')
        if policy=='coverage':
            source_order=('LRM' if q=='exists' else ''.join(k for k in ORDERS[q] if k!='M')+'M')
            feasible=proofs(q,[h.get(t,'U') for t in KEYS],h)
            if not feasible:
                for k in source_order:
                    if k in a:return {k:1.}
            return {next(iter(a)):1.}
        if policy=='query_blind_first' and not h:return {blind(c):1.}
        if policy=='randomized_first_then_exact' and not h:
            v=np.array(list(a.values()));pr=np.exp(-(v-v.min()));pr/=pr.sum()
            return dict(zip(a,pr))
        return {best(a):1.}
    return choose
def outcome(q,row,actor,method,travel,defer):
    # Each returned vector gives expected support, unsupported, deferral, number of images, metres and full loss.
    def step(h):
        out=np.zeros(6)
        for a,p in actor(q,row['front'],h,method).items():
            if a in ('defer','submit'):
                status='defer';path=''.join(h);isgood=False
                if a=='submit':
                    chosen=proofs(q,[h.get(k,'U') for k in KEYS],h)[0]
                    isgood=all(row['qualified'][KEYS.index(k)] for k in chosen)
                    status='supported' if isgood else 'unsupported'
                traveled=row['meters'] if 'M' in h else 0.;reads=1+len(h)
                bill=reads+travel*traveled+{'defer':defer,'unsupported':20,'supported':0}[status]
                vec=np.array([isgood,status=='unsupported',status=='defer',reads,traveled,bill])
            else:
                assert a not in h and 'M' not in h
                vec=step({**h,a:row['token'][KEYS.index(a)]})
            out+=p*vec
        return out
    if method=='clairvoyant':
        cands=[np.array([0,0,1,1,0,1+defer],dtype=float)]
        for path in viewsets(q,row,'detector'):
            n=1+len(path);m=row['meters'] if 'M' in path else 0
            cands.append(np.array([1,0,0,n,m,n+m*travel]))
        return min(cands,key=lambda v:(v[-1],-v[0]))
    return step({})
def run():
    fit=load('fit');jobs=load('action_statistics')['test'];expected=load('expected_public');out={}
    for travel,defer in TARIFFS:
        rows=defaultdict(list);cache={}
        for i,j in enumerate(jobs):
            meters=round(j['meters']*20)/20
            if meters not in cache:cache[meters]=solver(fit,meters,travel,defer)
            choose=cache[meters]
            for q in [*ORDERS,*(('exists',) if (travel,defer)==(2,12) else ())]:
                methods=('exact_training_model','fitted_fixed_order','randomized_first_then_exact','clairvoyant') if q=='exists' else METHODS
                for p in methods:rows[('exists' if q=='exists' else 'named',p)].append((i,outcome(q,j,choose,p,travel,defer)))
        outkey=f'metre_{travel}_defer_{defer}';out[outkey]={}
        for (q,method),z in rows.items():
            a=np.array([v for _,v in z]);tot=a.sum(axis=0);avg=a.mean(axis=0)
            rec=dict(jobs=len(a),supported=float(tot[0]),unsupported=float(tot[1]),deferred=float(tot[2]),support_given_issued=float(tot[0]/(tot[0]+tot[1])) if tot[0]+tot[1] else None,mean_reads=float(avg[3]),mean_metres=float(avg[4]),mean_realized_loss=float(avg[5]))
            if q=='named' and (travel,defer)==(2,12) and method in ('exact_training_model','fitted_fixed_order','query_blind_first','coverage'):
                old={'exact_training_model':'contingent','fitted_fixed_order':'fixed_scan','query_blind_first':'query_blind','coverage':'coverage'}[method];v=expected['status'][old]
                assert abs(v['loss']-rec['mean_realized_loss'])<1e-9 and abs(v['earned']*len(a)-rec['supported'])<1e-9,(method,v,rec)
            out[outkey].setdefault(q,{})[method]=rec
        for q in out[outkey].values():
            assert all(rec['mean_realized_loss']+1e-9>=q['clairvoyant']['mean_realized_loss'] for rec in q.values())
    write('price_results',out)
    print(json_summary(out['metre_2_defer_12']))
def json_summary(data):
    return {q:{k:(round(v['supported'],2),round(v['mean_realized_loss'],3)) for k,v in rows.items()} for q,rows in data.items()}
if __name__=='__main__':run()
