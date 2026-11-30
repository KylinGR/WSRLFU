"""Refit the observation model, replay every camera/movement choice and regenerate paired costs."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from math import isclose
import json
import numpy as np
from planner import Planner,ORDERS,POLICIES,STATES,claim
from public_stats import digest
H=Path(__file__).resolve().parent

def close(a,b):
    if isinstance(b,dict):
        assert set(a)==set(b);return all(close(a[k],v) for k,v in b.items())
    if isinstance(b,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(b,(int,float)):return isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
    return a==b
def run():
    data=json.loads((H/'action_statistics.json').read_bytes());expected=json.loads((H/'expected_public.json').read_bytes())
    fit=json.loads((H/'fit.json').read_bytes())
    contexts=fit['contexts'];joint=np.full((5,27),2/(5*27));quality={k:[1,2] for k in 'PN'}
    for front,obs,ok in data['training']:
        joint[contexts.index(front),STATES.index(tuple(obs))]+=1
        for o,v in zip(obs,ok):
            if o in quality:quality[o][0]+=v;quality[o][1]+=1
    fit_rates={k:a/b for k,(a,b) in quality.items()}
    assert np.array_equal(joint,np.array(fit['joint'])) and fit_rates==fit['cert_ok']
    model=Planner(fit);trials=[];ledger={};sig=[]
    metrics=('earned','unsupported','deferred','reads','m','moved','loss','true','false','indeterminate')
    for i,row in enumerate(data['test']):
        for p in POLICIES:
            for q,order in ORDERS.items():
                chooser=model.actor(q,row['front'],row['meters'],p)
                bought=['F'];receipt={};m=0
                while True:
                    act=chooser(receipt)
                    if act in ('defer','submit'):break
                    assert act not in bought and 'M' not in bought
                    bought.append(act);receipt[act]=row['token']['LRM'.index(act)]
                    if act=='M':m=row['meters']
                ans,evidence=claim(order,receipt) if act=='submit' else (None,())
                sig.append([i,p,q,bought,ans,list(evidence)])
                status='deferred' if ans is None else ('earned' if all(row['qualified']['LRM'.index(k)] for k in evidence) else 'unsupported')
                gold='none'
                for k in order:
                    x=row['reference']['LRM'.index(k)]
                    if x=='I':gold='?';break
                    if x=='P':gold=k;break
                bill=len(bought)+2*m+{'deferred':12,'earned':0,'unsupported':20}[status]
                v=np.array([status=='earned',status=='unsupported',status=='deferred',len(bought),m,m>0,bill,
                            ans is not None and gold==ans,ans is not None and gold!='?' and gold!=ans,
                            ans is not None and gold=='?'],dtype=float)
                ledger[i,p,q]=(v,bought,status);trials.append(bought)
    assert digest(sig)==data['trajectory_signature']
    jobs=data['test'];res={};matched={};first={};sw=Counter()
    for p in POLICIES:
        allrows=[];houses=defaultdict(list);pair=Counter();fc=Counter()
        for i,j in enumerate(jobs):
            for q in ORDERS:
                v,bought,_=ledger[i,p,q];allrows.append(v);houses[str(j['home'])].append(v)
                fc[q+':'+(bought[1] if len(bought)>1 else 'defer')]+=1
            for k in ('left','right'):
                a,b=(ledger[i,p,z+'_'+k] for z in ('local','away'))
                pair['matched_semantic_pairs']+=1
                pair['different_first_action']+=a[1][1:2]!=b[1][1:2]
                move=('M' in a[1])!=('M' in b[1]);pair['different_final_physical_position']+=move
                pair['different_physical_path_or_purchased_camera_sequence']+=a[1]!=b[1]
                if p=='contingent' and move:sw[a[2]+'→'+b[2]]+=1
        res[p]=dict(zip(metrics,np.mean(allrows,axis=0)))
        matched[p]=dict(semantic_intervention=pair,home={h:dict(zip(metrics,np.mean(v,axis=0))) for h,v in houses.items()})
        first[p]=fc
    assert close(res,expected['status']) and close(matched,expected['matched']) and close(first,expected['first_actions'])
    assert dict(sw)==expected['endpoint_pair_outcomes']
    records=sorted(set(x['record'] for x in jobs));homes=sorted(set(x['home'] for x in jobs));rng=np.random.default_rng(1485903217)
    mult=np.zeros((20000,len(records)),dtype=np.int16)
    for h in homes:
        ix=[r for r in records if any(x['home']==h and x['record']==r for x in jobs)]
        samples=rng.choice(ix,(20000,len(ix)),replace=True)
        for r in ix:mult[:,r]=np.sum(samples==r,axis=1)
    counts=np.bincount([x['record'] for x in jobs]);effects={}
    for p,stats in expected['effects'].items():
        effects[p]={}
        for metric in stats:
            col=metrics.index(metric)
            diff=np.array([np.mean([ledger[i,p,q][0][col]-ledger[i,'contingent',q][0][col] for q in ORDERS]) for i in range(len(jobs))])
            sums=np.bincount([x['record'] for x in jobs],weights=diff)
            sim=(mult@sums)/(mult@counts)
            effects[p][metric]=dict(mean=float(diff.mean()),interval=np.quantile(sim,[.0125,.9875]).tolist())
    assert close(effects,expected['effects'])
    cp=matched['contingent']['semantic_intervention']
    return dict(status='passed',training_routes=len(data['training']),test_routes=len(jobs),test_homes=len(homes),
          test_recordings=len(records),native_trajectory_replays=len(sig),purchased_read_events=sum(map(len,trials)),
          online_decision_signature=data['trajectory_signature'],fitted_model_exact=True,
          matched_semantic_pairs=cp,endpoint_pairs_with_both_answers_supported=sw['earned→earned'],
          strong_fixed_minus_contingent_cost=effects['fixed_scan']['loss'],
          query_blind_minus_contingent_cost=effects['query_blind']['loss'],
          registered_joint_test_passed=expected['two_registered_loss_comparisons_pass'])
if __name__=='__main__':print(json.dumps(run(),indent=2))
