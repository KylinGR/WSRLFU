"""Calibration-only exploration choice and held-out evaluation of upstream PO-UCT."""
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,hashlib,json,math,statistics,time
from functools import lru_cache
from pathlib import Path
import numpy as np

from model import CELLS,FIT,HERE,Environment,grade,named,value,direction
from upstream import Online,stream

BUDGETS=(128,1024,8192);CONSTANTS=(5,25,100)

def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

@lru_cache(None)
def setup(cell,heldout):
    t=time.process_time();env=Environment(cell,'test' if heldout else 'fit');pre=time.process_time()-t
    t=time.process_time();q={};opt=value(env.root,q);dp=time.process_time()-t
    t=time.process_time();planner=None if heldout else Online(env);adapt=time.process_time()-t
    return env,q,planner,(pre,dp,adapt)

def explore(job):
    c,cell,i=job;env,q,solver,_=setup(cell,False)
    a,t=solver.action(env.root,1024,c,stream(1342020001+i,cell,1024,()))
    return dict(c=c,cell=cell,seed=i,action=a,root_regret=q[()][a]-min(q[()].values()))

def tune(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(explore,[(c,cell,i) for c in CONSTANTS for cell in range(6) for i in range(8)]))
    scores={c:statistics.fmean(r['root_regret'] for r in rows if r['c']==c) for c in CONSTANTS}
    save('tuning.json',dict(chosen=min(CONSTANTS,key=lambda c:(round(scores[c],10),c)),mean_seconds=scores,rows=rows))

def evaluate_policy(env,policy,known):
    missing=0.;unknown=0.;wrong=0.;requested=0.
    def price(n,arrival):
        nonlocal missing,unknown,wrong,requested
        a=policy(n)
        if n.history not in known:missing+=arrival
        out=0.
        for w,opts in n.paths[a].items():
            for p,o,c in opts:
                if o==-1:
                    out+=n.weights[w]*p*c
                    if a=='F':
                        freq=arrival*n.weights[w]*p;requested+=freq
                        if n.report is None:unknown+=freq
                        elif env.graded:wrong+=freq*(n.report!=max(grade(w,'A'),grade(w,'B')))
                        else:
                            word=env.layouts[w][0];truth=tuple((word>>j)&1 for j in range(4))
                            truth=truth if env.contract=='raw' else any(truth)
                            wrong+=freq*(n.report!=truth)
        for mass,child in n.children[a].values():out+=mass*price(child,arrival*mass)
        return out
    cost=price(env.root,1.)+env.base
    return dict(cost=cost,unknown_given_order=unknown/requested,wrong_given_order=wrong/requested,missing_history_visits=missing)

def root_gap(q,a):return q[()][a]-min(q[()].values())

def execute(job):
    cell,budget,i,c=job;env,q,solver,prep=setup(cell,False);other,v,unused,_=setup(cell,True)
    pol={};clock=[];checked=set()
    def control(n):
        if n.history in pol:return pol[n.history]
        if len(n.actions)==1:a=n.actions[0]
        else:
            a,elapsed=solver.action(n,budget,c,stream(1342030001+i,cell,budget,n.history))
            clock.append((n.history==(),*elapsed))
        pol[n.history]=a;return a
    train=evaluate_policy(env,control,env.nodes)
    def deployed(n):
        if n.history in pol:return pol[n.history]
        if n.history in env.nodes:return control(env.nodes[n.history])
        return n.rollout
    test=evaluate_policy(other,deployed,env.nodes)
    a=pol[()];root_times=next(k for k in clock if k[0])
    timings=dict(root_cpu=root_times[1],root_wall=root_times[2],all_cpu=[z[1] for z in clock],all_wall=[z[2] for z in clock])
    return dict(cell=cell,seed=1342030001+i,budget=budget,c=c,root=a,root_direction=direction(a),
        root_wrong_direction_train=int(direction(a)!=direction(named(q[()]))),root_wrong_direction_test=int(direction(a)!=direction(named(v[()]))),
        root_opportunity_train_s=root_gap(q,a),root_opportunity_test_s=root_gap(v,a),
        train_loss_s=train['cost'],test_loss_s=test['cost'],train_regret_s=train['cost']-(env.base+min(q[()].values())),
        test_regret_s=test['cost']-(other.base+min(v[()].values())),conditional_unknown=test['unknown_given_order'],
        conditional_wrong=test['wrong_given_order'],fallback_visits=test['missing_history_visits'],planner_calls=len(clock),
        simulations=len(clock)*budget,policy={str(h):a for h,a in pol.items()},timings=timings)

def expected(cell):
    env,q,_,prep=setup(cell,False);test,v,_,tprep=setup(cell,True)
    def own(n):
        return named(q[n.history]) if n.history in q else n.rollout
    te=evaluate_policy(test,own,env.nodes);rol=evaluate_policy(test,lambda n:n.rollout,test.nodes)
    entry=dict(cell=cell,geometry=env.geo,contract=env.contract,model_public_histories=len(env.nodes),test_public_histories=len(test.nodes),
        train_root_q={a:x+env.base for a,x in q[()].items()},test_root_q={a:x+test.base for a,x in v[()].items()},
        train_root=named(q[()]),test_root=named(v[()]),test_oracle_loss_s=min(v[()].values())+test.base,
        exact_calibration_policy_on_test=te,rollout_on_test=rol,offset_model=env.base,offset_test=test.base)
    if not env.graded:
        r=json.loads((HERE.parent/'matched_station_move/results.json').read_bytes())
        rec=r['cells'][env.geo+'_'+env.contract]['fitted_policy_outcomes']
        key='start' if FIT['chosen'][env.geo+'_'+env.contract]['fit_optimal_class_margin']<0 else 'pass'
        entry['original_deployable_class']=key;entry['original_deployable_test_loss_s']=rec[key]['mission_loss']
    return entry,dict(cell=cell,train_preprocess_cpu=prep[0],exact_bellman_cpu=prep[1],generic_adapter_cpu=prep[2],test_preprocess_cpu=tprep[0])

def score(workers):
    c=json.loads((HERE/'tuning.json').read_bytes())['chosen']
    jobs=[(cell,b,i,c) for cell in range(6) for b in BUDGETS for i in range(24)]
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(execute,jobs,chunksize=2))
    baselines=[];timings=[]
    for cell in range(6):
        row,t=expected(cell);baselines.append(row);timings.append(t)
    groups=[];timegroups=[]
    rng=np.random.default_rng(1342040001)
    boot=rng.integers(0,24,(10000,24))
    for cell in range(6):
        for b in BUDGETS:
            subset=[r for r in rows if r['cell']==cell and r['budget']==b];n=len(subset);assert n==24
            keys=['root_wrong_direction_train','root_wrong_direction_test','root_opportunity_train_s','root_opportunity_test_s',
                  'train_loss_s','test_loss_s','train_regret_s','test_regret_s','conditional_unknown','conditional_wrong','fallback_visits','planner_calls']
            obj=dict(cell=cell,budget=b)
            for k in keys:
                a=np.asarray([r[k] for r in subset]);obj[k]=dict(mean=float(a.mean()),seed_bootstrap_95=list(np.quantile(a[boot].mean(1),[.025,.975])))
            groups.append(obj)
            times=[r['timings'] for r in subset]
            timegroups.append(dict(cell=cell,budget=b,root_cpu_median=statistics.median(r['root_cpu'] for r in times),
                                root_wall_median=statistics.median(r['root_wall'] for r in times),
                                decision_cpu_median=statistics.median(v for r in times for v in r['all_cpu']),
                                decision_wall_median=statistics.median(v for r in times for v in r['all_wall'])))
    for row in rows:row.pop('timings')
    save('policies.json',rows);save('results.json',dict(upstream='pomdp_py.POUCT 1.3.5.1',exploration_constant=c,baselines=baselines,groups=groups))
    save('timings.json',dict(preprocessing_and_oracle=timings,groups=timegroups))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['tune','score']);parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args();(tune if args.stage=='tune' else score)(args.workers)
