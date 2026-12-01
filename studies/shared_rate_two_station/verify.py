"""Independent raw-mask loss polynomials, pure policy construction, and saddle certificates."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SYMS = (-1,0,1,2)
TRAIN = {'office1-2','corridor1-2','home1-2'}


def head(h, a):
    return h+'|'+str(a)


def reports(signs):
    return [0]+[v for v in (-1,1) if v in signs]


def build_plans():
    # List reduced pure policies by operational order, without a sequence matrix.
    early_rules=[]
    late_rules=[]
    for s in SYMS:
        eh=f'root/E/{s}'; lh=f'root/L/{s}'
        late_rules.append([head(lh,y) for y in reports([s])])
        choices=[(head(eh,y),) for y in reports([s])]
        post=[tuple(head(eh+'/L/'+str(t), y) for y in reports([s,t])) for t in SYMS]
        choices.extend((head(eh,'L'),)+c for c in product(*post))
        early_rules.append(choices)
    pure=[('root|0',)]
    pure.extend(('root|E',)+sum(r,()) for r in product(*early_rules))
    pure.extend(('root|L',)+t for t in product(*late_rules))
    labels=sorted({s for x in pure for s in x})
    idx={s:j for j,s in enumerate(labels)}
    mat=np.zeros((len(pure),len(labels)))
    for i, policy in enumerate(pure):
        mat[i,[idx[k] for k in policy]]=1.
    assert len(pure)==16905
    return labels,mat


def masks_for_reports(rows,labels,fee,lam):
    n=len(rows); pol=np.zeros((len(labels),3))
    early,late=np.array([tuple(s['paid'][0] for s in r['menu']) for r in rows]).T
    ref=np.array([r['current'][0] for r in rows])
    times=np.array([r['separation_s'] for r in rows])
    for j, s in enumerate(labels):
        path,act=s.split('|')
        if act in ('E','L'): continue
        value=int(act); parts=path.split('/')[1:]
        acquired=list(zip(parts[::2],map(int,parts[1::2])))
        loss=fee*len(acquired)+lam*times*any(a=='L' for a,_ in acquired)
        loss+=1 if value==0 else np.where(ref==0,1,2*(value!=ref))
        masks=[]
        for de,dl in product((0,1),repeat=2):
            obs={'E':np.full(n,2) if de else early,'L':np.full(n,2) if dl else late}
            match=np.ones(n,bool)
            for a,signal in acquired: match &= obs[a]==signal
            masks.append(float(loss[match].sum()/n))
        a,b,c,d=masks
        pol[j]=a,b+c-2*a,a-b-c+d
    return pol


def independent_regret(quads, coeff, lo, hi):
    ds=(coeff-quads).T
    best=max(float(np.max(ds[0]+p*ds[1]+p**2*ds[2])) for p in (lo,hi))
    curved=ds[2] < -1e-13
    center=-ds[1,curved]/(2*ds[2,curved]); inside=(lo<center)&(center<hi)
    if np.any(inside):
        vertex=ds[0,curved]-ds[1,curved]**2/(4*ds[2,curved])
        best=max(best,float(max(vertex[inside])))
    return best


def finite_dual(quads,competitors,rates):
    pts=np.array([[1,p,p*p] for p in rates]).T
    costs=quads@pts
    regrets=competitors@pts - costs.min(axis=0)
    sol=linprog(np.r_[np.zeros(len(rates)),-1.],
                A_ub=np.c_[-regrets,np.ones(len(regrets))],b_ub=np.zeros(len(regrets)),
                A_eq=[np.r_[np.ones(len(rates)),0]],b_eq=[1.],
                bounds=[(0,1)]*len(rates)+[(None,None)],method='highs')
    assert sol.success
    return -sol.fun


def run():
    fit=json.loads((HERE/'fit.json').read_bytes())
    test=json.loads((HERE/'results.json').read_bytes())
    frozen=json.loads((HERE/'frozen.json').read_bytes())
    sha=sha256((HERE/'frozen.json').read_bytes()).hexdigest()
    assert sha==fit['frozen_sha256']==test['fit_sha256']
    all_rows=json.loads((HERE.parent/'registered_ray_patrol'/'measurements.json').read_bytes())
    labels,P=build_plans(); full=np.arange(len(P))
    single=P[:,[i for i,s in enumerate(labels) if s.startswith('root/E/') and s.endswith('|L')]].sum(axis=1)==0
    errors=[]
    def check(observed, expected):
        errors.append(float(np.max(np.abs(np.asarray(observed)-np.asarray(expected)))))
    def vec(table):
        return np.array([table.get(k,0.) for k in labels])
    rates=test['registered_rates']
    for training in (True,False):
        rows=[r for r in all_rows if r['menu'] and (r['visit'] in TRAIN)==training]
        assert len(rows)==(102 if training else 479)
        for k, data in frozen.items():
            f,l=map(float,k.split('/'))
            A=masks_for_reports(rows,labels,f,l)
            pure=P@A
            for name,table in data['policies'].items():
                coef=vec(table)@A
                if training:
                    reported=fit['all_conditions'][k]['fitted_scores'][name]
                    check(coef,reported['coeff'])
                    check(independent_regret(pure,coef,0.,.5),reported['worst'])
                else:
                    reported=test['conditions'][k]['policies'][name]
                    check([coef@[1,p,p*p] for p in rates],np.array(reported['metrics_by_rate'])[:,0])
                    check(independent_regret(pure,coef,0.,.5),reported['hindsight_in_range'][0])
                    check(independent_regret(pure,coef,.5,1.),reported['hindsight_out_of_range'][0])
            if not training:continue
            for name, game in fit['all_conditions'][k]['certificates'].items():
                check(finite_dual(pure,pure[single if name=='one_station' else full],game['exchange_points']),game['finite_lower'])
            census=fit['all_conditions'][k]['census']
            for tag,wit in data['census_witnesses'].items():
                x,y=(vec(wit[z]) for z in ('policy_id','opponent_id'))
                record=census[tag]
                check(x,P[record['policy_id']]);check(y,P[record['opponent_id']])
                coeff=(x-y)@A; p=record['p']
                if tag=='pair_witness':
                    check(coeff,record['difference_coeff'])
                    check(coeff@[1,p,p*p],record['interior_difference'])
                else:
                    check(independent_regret(pure,x@A,0.,.5),record['continuous_regret'])
                    check(coeff@[1,p,p*p],record['continuous_regret'])
    # Known quadratic from two independent failures governed by the same p.
    fixture=np.array([0.,1.,-2.]); zero=np.array([[0.,0.,0.]])
    check(independent_regret(zero,fixture,0.,.5),.125)
    assert max(errors)<1e-8,max(errors)
    out={'all_pure':len(P),'one_station_pure':int(sum(single)),
         'tests':len(errors),'largest_error':max(errors),'freeze_sha256':sha,
         'direct_mask_metric_agreement':test['direct_ticket_vs_quadratic_max_error'],
         'analytic_fixture_endpoint_excess':0.,'analytic_fixture_interior_excess':.125}
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    run()
