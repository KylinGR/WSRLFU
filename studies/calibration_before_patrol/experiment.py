"""Forecast the value of historical shutter calibration in the priced patrol."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'priced_archive_patrol'
sys.path.insert(0, str(PREVIOUS))
from transfer import Forced, actual_cost
from evaluate import index, assess
from model import Planner, load, merge

SIZES = (0, 4, 16, 64)
RATES = np.linspace(0, 0.5, 101)
SERVICES = ('late12', 'free-clock')


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')


def interval(k, n):
    if not n:
        return 0., .5
    lower = beta.ppf(.025, k, n-k+1) if k else 0.
    upper = beta.ppf(.975, k+1, n-k) if k<n else 1.
    return (float(lower), float(min(upper,.5))) if lower<=.5 else (0.,.5)


def deployment(lines, low, high):
    cost = lines[:,0,None] + lines[:,1,None]*np.array([low,high])
    regret = cost-cost.min(axis=0)
    m=len(lines)
    lp=linprog(np.r_[np.zeros(m),1.], A_ub=np.c_[regret.T,[-1.,-1.]],b_ub=[0.,0.],
               A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],bounds=[(0.,1.)]*m+[(0.,None)],method='highs')
    if not lp.success:
        raise RuntimeError(lp.message)
    # Independent one-dimensional minimax dual: the largest gap between
    # the lower envelope and its endpoint chord occurs at a vertex.
    points=[low,high]
    for i,(a,b) in enumerate(lines):
        for c,d in lines[:i]:
            if abs(d-b)>1e-12:
                x=(a-c)/(d-b)
                if low<x<high:
                    points.append(x)
    v0,v1=cost.min(axis=0)
    x=np.asarray(points)
    chord=v0+(x-low)*(v1-v0)/(high-low) if high>low else v0
    dual=float(np.max(np.min(lines[:,0,None]+lines[:,1,None]*x,axis=0)-chord))
    if abs(dual-lp.fun)>1.e-7:
        raise ArithmeticError((low,high,dual,lp.fun))
    return lp.x[:m].tolist(),float(lp.fun),abs(float(lp.fun)-dual)


def fit():
    envelope=json.loads((PREVIOUS/'envelope.json').read_bytes())
    fitted={}
    err=0.
    for svc in SERVICES:
        planes=envelope[svc]['planes']
        lines=np.asarray([[p['coef'][0]+8*p['coef'][2],p['coef'][1]] for p in planes])
        choose=lambda p:int(np.argmin(lines[:,0]+p*lines[:,1]))
        states={}
        for n in SIZES:
            rows=[]
            for k in range(n+1):
                low,high=interval(k,n)
                weights,value,diff=deployment(lines,low,high)
                err=max(err,diff)
                rows.append(dict(k=k,interval=[low,high],weights=weights,value=value,
                                 plugin=choose(min(.5,k/n) if n else .25),middle=choose((low+high)/2)))
            states[n]=rows
        fitted[svc]=dict(planes=planes,lines=lines.tolist(),by_size=states)
    write(HERE/'frozen.json',dict(fitted=fitted,largest_independent_dual_gap=err,
                                  model_sha256=sha256((PREVIOUS/'envelope.json').read_bytes()).hexdigest()))
    print('independent fit dual error',err)


def costs_at_test(planes,svc,bank,track):
    totals=[]
    for plane in planes:
        p,fee=plane['anchor']
        control=Forced(Planner(bank,svc,fee,p),plane['a'])
        ends=[]
        for rate in (0.,.5):
            rows=assess(control,'joint',track,12,rate)['layout']
            ends.append(np.mean([actual_cost(row,8.) for row in rows]))
        totals.append(ends)
    a=np.asarray(totals)
    return a[:,0,None]+2*RATES*(a[:,1,None]-a[:,0,None])


def score():
    seal=(HERE/'frozen.json').read_bytes()
    fitted=json.loads(seal)['fitted']
    track=index(load('test'),12)
    bank=merge(load('fit'))
    groups={}
    for svc,f in fitted.items():
        lines=np.array(f['lines'])
        train=lines[:,0,None]+lines[:,1,None]*RATES
        test=costs_at_test(f['planes'],svc,bank,track)
        best=np.argmin(train,axis=0)
        output={}
        for n in SIZES:
            rows=f['by_size'][str(n)]
            prob=binom.pmf(np.arange(n+1)[:,None],n,RATES)
            assert np.allclose(prob.sum(axis=0),1)
            intervals=np.asarray([r['interval'] for r in rows])
            cover=((intervals[:,0,None]<=RATES)&(intervals[:,1,None]>=RATES))
            weights=np.array([r['weights'] for r in rows])
            dispatch={'interval':weights,'plugin':np.eye(len(lines))[[r['plugin'] for r in rows]],
                      'midpoint':np.eye(len(lines))[[r['middle'] for r in rows]],
                      'ignore':np.tile(f['by_size']['0'][0]['weights'],(n+1,1))}
            objectives={}
            for method,mix in dispatch.items():
                record={}
                for split,panel in [('fit',train),('heldout',test)]:
                    loss=np.sum(prob*(mix@panel),axis=0)
                    excess=loss-panel[best,np.arange(len(RATES))]
                    record[split]=dict(mean_excess=float(excess.mean()),max_excess=float(excess.max()),
                                       peak_rate=float(RATES[np.argmax(excess)]),excess=excess.tolist())
                    if method=='interval' and split=='fit':
                        bounded=(mix@panel-panel[best,np.arange(len(RATES))])<=np.asarray([r['value'] for r in rows])[:,None]+1e-8
                        assert np.all(~cover|bounded)
                objectives[method]=record
            coverage=np.sum(prob*cover,axis=0)
            assert coverage.min()>=.95-1.e-8
            output[str(n)]=dict(min_grid_coverage=float(coverage.min()),conditional_certificate_mean=float(np.mean(np.asarray([r['value'] for r in rows])@prob)),methods=objectives)
        chosen={}
        for price in (0.,.25,1.):
            vals=[output[str(n)]['methods']['interval']['fit']['max_excess']+n*price for n in SIZES]
            n=SIZES[np.argmin(vals)]
            chosen[str(price)]=dict(fit_selected_n=n,heldout_max_with_cost=output[str(n)]['methods']['interval']['heldout']['max_excess']+n*price)
        groups[svc]=dict(sizes=output,charged_selection=chosen)
    write(HERE/'results.json',dict(frozen_sha256=sha256(seal).hexdigest(),rates=RATES.tolist(),services=groups))
    for svc in groups:
        print(svc,[(n,*[round(groups[svc]['sizes'][str(n)]['methods'][m]['heldout']['max_excess'],4) for m in ('interval','plugin','midpoint','ignore')]) for n in SIZES],groups[svc]['charged_selection'])


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage',choices=('fit','score'))
    args=ap.parse_args()
    fit() if args.stage=='fit' else score()
