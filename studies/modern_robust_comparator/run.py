"""Native AB-HSVI and KAPS comparisons on executable two-floor source-inspection policies."""
from __future__ import annotations
import argparse
import contextlib
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.optimize import linprog
from native_ab import ab_solve
from public_history import GAMMA,history_model,export_history_policy
from plans import Branches,SequenceGame,CONDITIONS,POINTS,INDEX,HERE,compile_plans


def put(name,obj):
    (HERE/name).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')


def get(name):
    return json.loads((HERE/name).read_bytes())


def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def seal(g,x):
    return {'/'.join(k):float(v) for k,v in zip(g.columns,x) if v>1e-12}


def thaw(g,z):
    x=np.array([z.get('/'.join(k),0.) for k in g.columns])
    assert np.max(abs(g.A@x-g.b))<1e-7
    return x


def mix(cost):
    n=len(cost)
    s=linprog(np.r_[np.zeros(n),1.],A_ub=np.column_stack((cost.T,-np.ones(cost.shape[1]))),b_ub=np.zeros(cost.shape[1]),
              A_eq=[np.r_[np.ones(n),0.]],b_eq=[1.],bounds=[(0.,1.)]*n+[(None,None)],method='highs')
    assert s.success
    return s.x[:-1],float(s.fun)


def kaps(args,tmp,model,mode,maxk,limit=60):
    output=tmp/'kaps_output.json'
    # The upstream timer applies per search node. A caller-level bound keeps a
    # difficult diagnostic from blocking unrelated radio regimes indefinitely.
    end_to_end=25 if mode=='history' and limit<45 else 130
    try:
        result=subprocess.run([args.kpython,str(HERE/'kaps_native.py'),str(args.kaps),mode,str(model),str(output),
                               '--max-k',str(maxk),'--limit',str(limit)],capture_output=True,text=True,timeout=end_to_end)
    except subprocess.TimeoutExpired:
        return {'timeout':True,'outer_seconds':end_to_end}
    if result.returncode:
        raise RuntimeError(result.stderr+'\n'+result.stdout[-2000:])
    return json.loads(output.read_bytes())


def fit(args):
    branches=Branches('fit');fits={};deploy={}
    ref_full=get_file(HERE.parent/'sequence_policy_audit'/'fit.json')
    for service,fee in CONDITIONS:
        key=f'{service}/{fee}'; t0=time.perf_counter()
        g=SequenceGame(branches,service,fee)
        tree_seconds=time.perf_counter()-t0;t0=time.perf_counter()
        plans,counts=compile_plans(g)
        compile_seconds=time.perf_counter()-t0
        cost=plans@g.total[:,INDEX['loss']].T
        best=cost.min(axis=0);oracle=[g.known(i)[0] for i in range(len(POINTS))]
        assert np.max(abs(best-oracle))<1e-7
        reg=cost-best[None,:]; out={'compiler':counts,'native_tree_seconds':tree_seconds,'pareto_seconds':compile_seconds,'methods':{}}
        sealed={'plans':[seal(g,x) for x in plans],'methods':{},'fit_cost_by_plan_by_shift':cost.tolist()}
        def add(name,selectors,info):
            selectors=np.asarray(selectors)
            if selectors.ndim==1:selectors=np.repeat(selectors[None,:],len(POINTS),axis=0)
            assert selectors.shape==(len(POINTS),len(plans)) and np.max(abs(selectors.sum(axis=1)-1))<1e-6
            losses=(cost.T*selectors).sum(axis=1)
            sealed['methods'][name]=selectors.tolist()
            out['methods'][name]={**info,'fit_corner_max_cost':float(max(losses[:4])),
                                  'fit_corner_max_regret':float(max(losses[:4]-best[:4]))}
        with tempfile.TemporaryDirectory(prefix='ab-kaps-') as td:
            tmp=Path(td)
            for name,mat in [('ab_cost',cost[:,:4]),('ab_regret',reg[:,:4])]:
                # The common positive offset accommodates the authors' nonnegative
                # LP epigraph and cancels from all expected decision comparisons.
                shifted=512.-mat
                with (tmp/'ab_stdout.log').open('w') as log,contextlib.redirect_stdout(log):
                    w,info=ab_solve(args.ab,tmp,shifted)
                _,ind=mix(mat)
                info.update(reference_highs=ind,abs_native_vs_independent=abs(512.-info['value']-ind))
                assert info['abs_native_vs_independent']<2e-5
                add(name,w,info)
            file=tmp/'menu.npz';np.savez(file,cost=cost[:,:4])
            ks=kaps(args,tmp,file,'menu',4)
            out['kaps_macro_seconds']=ks['total_seconds']
            for k,rec in ks['results'].items():
                indices=[p[0] for p in rec['policies']]
                exact=min(np.max(reg[list(comb),:4].min(axis=0)) for comb in combinations(range(len(plans)),int(k)))
                assert abs(exact-rec['regret'])<1e-6 and abs(rec['bound']-exact)<1e-6
                assert np.max(abs(np.array(rec['measured_values'])+cost[indices,:4]))<1e-7
                if int(k)==1:assert abs(exact-ref_full['conditions'][key]['best_deterministic_milp']['maximum_regret'])<1e-7
                prep=cost[indices]
                selected=np.array([indices[np.flatnonzero(prep[:,j]<=prep[:,j].min()+1e-9)[0]] for j in range(cost.shape[1])])
                rv=np.eye(len(plans))[selected]
                add('kaps_reveal_'+k,rv,{'menu':indices,'native_regret_bound':rec['bound'],'native_seconds':rec['native_seconds'],
                                         'enumerated_menu_regret':float(exact)})
                w,value=mix(reg[indices,:4]);blind=np.zeros(len(plans))
                for i,prob in zip(indices,w):blind[i]+=prob
                add('kaps_blind_'+k,blind,{'menu':indices,'optimal_blind_value_for_menu':value})
            model=history_model(g)
            hfile=tmp/'history.npz';np.savez(hfile,P=model[0],R=model[1],gamma=GAMMA)
            direct=kaps(args,tmp,hfile,'history',4,45 if key=='late12/8' else 4)
            if direct.get('timeout'):
                assert key!='late12/8'
                out['direct_kaps']=direct
            else:
                records={}
                for k,rec in direct['results'].items():
                    vectors=np.vstack([export_history_policy(g,model,p) for p in rec['policies']])
                    direct_cost=vectors@g.total[:,INDEX['loss']].T
                    assert np.max(abs(direct_cost[:,:4]+np.array(rec['measured_values'])))<1e-7
                    native_reg=float(np.max(direct_cost[:,:4].min(axis=0)-best[:4]))
                    macro=out['methods']['kaps_reveal_'+k]['fit_corner_max_regret']
                    assert abs(native_reg-rec['regret'])<1e-6 and rec['bound']<=macro+1e-6 and native_reg+1e-6>=macro
                    records[k]={'native_seconds':rec['native_seconds'],'regret':native_reg,'bound':rec['bound'],
                                'certified_macro_value':macro,'direct_menu_train_loss':direct_cost.tolist(),
                                'direct_menu':[seal(g,v) for v in vectors]}
                sealed['primitive_history_menus']={k:{name:fields[name] for name in ('direct_menu','direct_menu_train_loss')} for k,fields in records.items()}
                out['direct_kaps']={'states':direct['states'],'actions':direct['actions'],'total_seconds':direct['total_seconds'],
                                    'by_k':{k:{s:v for s,v in z.items() if s not in ('direct_menu','direct_menu_train_loss')} for k,z in records.items()}}
        add('model_informed',np.eye(len(plans))[cost.argmin(axis=0)],{'access':'true deployment rates supplied before dispatch'})
        fits[key]=out;deploy[key]=sealed
        print(key,counts['nondominated'],out['methods']['ab_cost']['fit_corner_max_cost'],out['methods']['ab_regret']['fit_corner_max_regret'],
              [round(out['methods'][f'kaps_reveal_{i}']['fit_corner_max_regret'],4) for i in range(1,5)],flush=True)
    put('frozen.json',deploy);put('fit.json',{'fit_layouts':len(branches.layouts),'fit_branches':len(branches.branches),
          'policy_sha256':digest('frozen.json'),'protocol_sha256':digest('PROTOCOL.md'),'regimes':fits})


def get_file(f):
    return json.loads(f.read_bytes())


def score():
    info=get('fit.json');freeze=get('frozen.json')
    assert digest('frozen.json')==info['policy_sha256'] and digest('PROTOCOL.md')==info['protocol_sha256']
    branches=Branches('test');results={}
    for service,fee in CONDITIONS:
        key=f'{service}/{fee}';g=SequenceGame(branches,service,fee)
        spec=freeze[key]; plans=np.vstack([thaw(g,s) for s in spec['plans']])
        def metrics(vectors,weights):
            x=np.asarray(weights)@vectors
            rows=[]
            for j in range(7):
                score=g.score(x[j])[j]
                per=g.layout_stats[:,j,INDEX['loss']]@x[j]
                assert abs(float(np.mean(per))-score['loss'])<1e-7
                rows.append({'means':score,'layout_loss':per.tolist()})
            return rows
        start=time.perf_counter()
        ref=metrics(plans,spec['methods']['model_informed'])
        def summary(rows):
            loss=np.array([r['means']['loss'] for r in rows]);diff=loss-[r['means']['loss'] for r in ref]
            return {'worst_loss':float(max(loss)), 'worst_excess':float(max(diff)),'per_shift':rows,'excess':diff.tolist()}
        entry={n:summary(metrics(plans,ws)) for n,ws in spec['methods'].items()}
        if 'primitive_history_menus' in spec:
            for k,rec in spec['primitive_history_menus'].items():
                pv=np.stack([thaw(g,s) for s in rec['direct_menu']]);train=np.asarray(rec['direct_menu_train_loss'])
                arg=[np.flatnonzero(train[:,j]<=min(train[:,j])+1e-9)[0] for j in range(train.shape[1])]
                entry['primitive_kaps_reveal_'+k]=summary(metrics(pv,np.eye(len(pv))[arg]))
        results[key]={'methods':entry,'evaluation_seconds':time.perf_counter()-start}
    put('results.json',{'heldout_layouts':len(branches.layouts),'heldout_branches':len(branches.branches),'registered_shifts':POINTS[:7],
                        'policy_sha256':digest('frozen.json'),'regimes':results})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','test']);p.add_argument('--ab',type=Path);p.add_argument('--kaps',type=Path);p.add_argument('--kpython');args=p.parse_args()
    fit(args) if args.phase=='fit' else score()
