"""Generic normal-form regret audit independent of Bellman LP formulation."""
from itertools import product
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from planner import Arc,LazySource,choose,exact
from recourse import root_gap
from domains import topology,weights,native,source_models

HERE=Path(__file__).resolve().parent

def affine_policies(graph,length):
    layers=[];by_root=None
    for arcs in graph:
        by_root=[]
        for a in arcs:
            choices=[layers[child] for _,child in a.after]
            plans=[]
            for suffix in product(*choices):
                v=np.array([a.fixed,*a.sources])
                for (p,_),policy in zip(a.after,suffix):
                    v+=p*policy
                plans.append(v)
            by_root.append(np.stack(plans))
        layers.append(np.concatenate(by_root))
    return by_root

def worst(one,rival,lo,hi):
    # For each fixed competing strategy maximize the lower envelope of
    # all candidate continuations. This explicitly permits a new optimal
    # continuation for EACH model completion, including interior completions.
    out=-np.inf
    for r in rival:
        diff=one-r
        sol=linprog([0.]*len(lo)+[-1.],A_ub=np.c_[-diff[:,1:],np.ones(len(diff))],
                    b_ub=diff[:,0],bounds=list(zip(lo,hi))+[(None,None)],method='highs')
        assert sol.success
        out=max(out,-sol.fun)
    return float(out)

def checks():
    rng=np.random.default_rng(284461)
    mins=[];certs=0
    for k in range(36):
        d=1+k%3
        def arc(name):
            return Arc(name,float(rng.uniform(0,5)),tuple(rng.uniform(0,1,d)))
        g=[[arc('inspect A'),arc('inspect B')],[arc('inspect A'),arc('inspect B')],
           [arc('stop'),arc('inspect immediately'),Arc('look',float(rng.uniform(0,1)),tuple(np.zeros(d)),((.35,0),(.65,1)))]]
        plans=affine_policies(g,d)
        lo=rng.uniform(0,.45,d);hi=lo+rng.uniform(.5,3,d)
        for i,j in product(range(3),repeat=2):
            if i==j:continue
            general=worst(plans[i],plans[j],lo,hi)
            special=root_gap(g,2,i,j,lo,hi)
            mins.append(abs(special-general))
        for mode in ('paired','absolute','recourse'):
            data=rng.uniform(lo[:,None],hi[:,None],(d,2))
            s=LazySource([.35,.65],data,lo,hi)
            ans=choose(g,s,mode)
            low,high=s.interval();i=ans['action']
            ca=max(worst(plans[i],plans[j],low,high) for j in range(3) if i!=j)
            assert ca<=ans['regret_bound']+1e-7
            certs+=1
    assert max(mins)<1e-7
    return {'pairwise_normal_form_LPs':len(mins),'max_gap_disagreement':max(mins),'uniform_lazy_certificates_checked':certs}

def counterexample():
    g=[[Arc('first continuation',0.,(1.,)),Arc('second continuation',.5,(0.,))],
       [Arc('leave choice open',0.,(0.,),((1.,0),)),Arc('other root',.3,(.5,))]]
    plans=affine_policies(g,1)
    def fixture():return LazySource([1.],[[.23]],[0.],[1.])
    by={mode:choose(g,fixture(),mode) for mode in ('paired','absolute','recourse')}
    root_worst=worst(plans[0],plans[1],[0.],[1.])
    fixed=[worst(np.array([p]),plans[1],[0.],[1.]) for p in plans[0]]
    assert np.isclose(root_worst,-.05) and np.allclose(fixed,.2)
    assert by['recourse']['paid']==0<by['paired']['paid']
    return {'root_worst_excess':root_worst,'fixed_continuation_worst_excess':fixed,'policies':by}

def recheck():
    graph,cells,rows=native()
    results=[]
    for depth,k,shape,omit,kind in product((2,3),(2,16,64),('uniform','head'),(50,90),('constant','coupled')):
        nominal=topology(depth,omit,False,rows);changed=topology(depth,omit,True,rows)
        p=weights(k,shape);data=source_models(k,omit,kind);s=LazySource(p,data,[0.]*3,[omit]*3)
        old=choose(nominal,s);new=choose(changed,s)
        pi,v,vals=exact(changed,data@p)
        assert vals[new['action']]-v<1e-7
        results.append({'input':[depth,k,shape,omit,kind],'old':old['name'],'new':new['name'],'old_reads':old['paid'],
                        'new_reads':new['paid'],'regret_if_stale':float(vals[old['action']]-v)})
    return {'scenarios':len(results),'action_changes':sum(r['old']!=r['new'] for r in results),
            'requiring_more_models':sum(r['new_reads']>0 for r in results),
            'maximum_stale_regret':max(r['regret_if_stale'] for r in results),'details':results}

def native_reopen():
    graph,cells,_=native()
    def base():
        st=LazySource([.125,.875],cells,[0.,0.],[90.,90.])
        choose(graph,st,'recourse')
        return st
    def gap(p):
        hi=[90.*(1-p)]*2
        return max(root_gap(graph,2,3,j,[0.,0.],hi) for j in range(3))
    l=.5;h=1.
    for _ in range(50):
        m=(l+h)/2
        if gap(m)<=0:
            h=m
        else:
            l=m
    st=base();st.replace_public_prior([.5,.5])
    rerun=choose(graph,st,'recourse')
    counterfactual=[]
    for fee in [0.,2.,4.,8.,12.]:
        copy=[a.copy() for a in graph];a=copy[-1][-1]
        copy[-1][-1]=Arc(a.name,a.fixed+fee,a.sources,a.after)
        st=base();rep=choose(copy,st,'recourse')
        counterfactual.append({'added_price_not_a_measured_delay':fee,'new_reads':rep['paid'],'choice':rep['name']})
    return {'minimum_majority_mass_for_certified_side_after_two_rows':h,
            'balanced_residual_worst_excess':gap(.5),'original_prior_residual_worst_excess':gap(.875),
            'new_reads_after_public_prior_changes_to_half':rerun['paid'],'new_root_after_prior_change':rerun['name'],
            'counterfactual_tariff':counterfactual}

def main():
    d={'exact':checks(),'witness_failure':counterexample(),'public_queue_revalidation':recheck(),'native_retained_model':native_reopen()}
    (HERE/'independent.json').write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(d['exact'],{k:v for k,v in d['public_queue_revalidation'].items() if k!='details'})
if __name__=='__main__':main()
