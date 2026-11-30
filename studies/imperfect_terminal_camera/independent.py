"""Dual matrix-game extrema, full decision-rule enumeration, and measured audit."""
from pathlib import Path
from itertools import product
from collections import defaultdict,Counter
import json
import numpy as np
from scipy.optimize import linprog
from plan import file_rows
HERE=Path(__file__).resolve().parent
D=HERE.parent/'deferred_receipt_model'
import sys
sys.path.insert(0,str(D))
from domains import native

def extrema(rows,source,cells,known,p,w,which):
    # Independent extremes on convex hull of all deterministic unknown emitters.
    masks=list(product((False,True),repeat=2));free=[c for c in range(2) if not known[c]]
    out=[]
    for j in which:
        fills=list(product((0,1,2),repeat=len(free)))
        matrix=[]
        for endorse in masks:
            v=[]
            for filling in fills:
                d=dict(zip(free,filling));risk=0.
                for c in (0,1):
                    if c in d:
                        prob=np.eye(3)[d[c]]
                    else:prob=cells[source,c,j]
                    for y,py in enumerate(prob):
                        loss=90 if y==2 or not endorse[y] else (0 if y==c else w)
                        risk+=(p if c else 1-p)*py*loss
                v.append(risk)
            matrix.append(v)
        a=np.array(matrix)
        # Dual of maximum Bayes loss over unknown class-conditionals.
        # Randomize among all four admissible terminal accept masks.
        b=linprog([0.,0.,0.,0.,1.],A_ub=np.c_[a.T,-np.ones(len(fills))],b_ub=np.zeros(len(fills)),
                  A_eq=[[1,1,1,1,0]],b_eq=[1],bounds=[(0,1)]*4+[(None,None)],method='highs')
        assert b.success
        out.append([float(a.min()),float(b.fun)])
    return np.mean(out,axis=0)

def planes(graph):
    out=[]
    for a in graph[-1]:
        if not a.after:
            out.append(np.array([[a.fixed,*a.sources]]));continue
        bank=[]
        for chosen in product(*[graph[child] for _,child in a.after]):
            part=np.array([a.fixed,*a.sources])
            for (p,_),suffix in zip(a.after,chosen):
                part+=p*np.array([suffix.fixed,*suffix.sources])
            bank.append(part)
        out.append(np.array(bank))
    return out

def root_risk(forms,a,lo,hi):
    worst=0.
    for b,other in enumerate(forms):
        if a==b:continue
        for challenger in other:
            df=forms[a]-challenger
            res=linprog([0.,0.,-1.],A_ub=np.c_[-df[:,1:],np.ones(len(df))],b_ub=df[:,0],
                        bounds=list(zip(lo,hi))+[(None,None)],method='highs')
            assert res.success
            worst=max(worst,-res.fun)
    return worst

def camera_audit():
    fit,_=file_rows('fit');gold=json.loads((HERE/'fit_plans.json').read_bytes())
    raw=np.zeros((2,2,6,3),int)
    for rr in fit:
        if rr['eligible'] and rr['ok']:
            for j,tag in enumerate(rr['obs']):raw[int(rr['p'].endswith('wait')),rr['c'],j,tag%3]+=1
    graph,_,_=native();forms=planes(graph)
    bound_err=regret_err=0.;bound_n=root_n=0
    for desc,plan in gold.items():
        mode,s,w=desc.split('/');p=float(s);w=int(w)
        z=raw.sum(axis=2,keepdims=True) if mode=='hidden' else raw[:,:,:1] if mode=='clean' else raw
        assert np.array_equal(z,plan['confusion_counts']);cf=z/z.sum(axis=-1,keepdims=True)
        cache={}
        for maskstr,v in plan['subsets'].items():
            m=[int(n) for n in maskstr];ex=[]
            for source in range(2):
                key=(source,tuple(m[source*2:source*2+2]))
                if key not in cache:
                    cache[key]=extrema(fit,source,cf,key[1],p,w,range(z.shape[2]));bound_n+=1
                ex.append(cache[key])
            ex=np.array(ex).T
            bound_err=max(bound_err,abs(ex-np.array(v['source_cost_box'])).max())
            if desc=='hidden/0.875/180':
                risk=root_risk(forms,['pass','wait','descend','side'].index(v['root']),*ex)
                regret_err=max(regret_err,abs(risk-v['regret']));root_n+=1
    assert bound_err<1e-8 and regret_err<1e-8
    return {'independent_confusion_bounds':bound_n,'max_bound_discrepancy':bound_err,
            'independent_primary_full_policy_regrets':root_n,'max_regret_discrepancy':regret_err}

def audit_worlds():
    test,labs=file_rows('test')
    locked=json.loads((HERE/'fit_plans.json').read_bytes())['hidden/0.875/180']
    expected=json.loads((HERE/'results.json').read_bytes())['conditions_by_setting']['hidden/0.875/180']['partial']
    perclass=defaultdict(Counter);mass=total=forced=fixed_omit=0.;reports=Counter();penal_by_source=defaultdict(list)
    for r in test:
        s=r['side'];chosen=r['p']==('s_wait' if s==1 else 's_descend')
        if not chosen:continue
        c=r['c'];wt=.875 if c else .125
        for j,y in enumerate(r['obs']):
            # Compute the full empirical posterior on a named terminal symbol
            # without using the fitted action tree.
            site=int(r['p']=='s_wait');rates=np.array(locked['confusion_counts'])[site,:,0,:]
            rates=rates/rates.sum(axis=1,keepdims=True)
            if y<0:approve=False
            else:
                good=(.875 if y else .125)*rates[y,y]
                wrong=(.125 if y else .875)*rates[1-y,y]
                approve=good>wrong+1e-12
            value=y if approve else -1
            penalty=90. if value==-1 else 0. if value==c else 180.
            always=90. if y<0 else 0. if y==c else 180.
            status='unknown' if value<0 else 'supported' if c==value else 'wrong'
            reports[status]+=1;perclass[str(c)][status]+=1
            penal_by_source[f'{site}/{c}'].append(penalty)
            total+=wt*(r['seconds']+penalty);forced+=wt*(r['seconds']+always);mass+=wt
    assert abs(total/mass-expected['mean']['loss'])<1e-8
    for k,v in reports.items():assert expected['unweighted_counts'][k]==v
    times=[r['seconds'] for r in test if r['p']=='pass']
    return {'primary_independent_counts':dict(reports),'mean_loss':total/mass,'same_motion_accept_every_named':forced/mass,
            'pass_and_omit':float(np.mean(times))+90.,
            'observed_terminal_loss_by_site_and_class':{k:float(np.mean(v)) for k,v in penal_by_source.items()}}
if __name__=='__main__':
    r={**camera_audit(),**audit_worlds()}
    (HERE/'independent.json').write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(r)
