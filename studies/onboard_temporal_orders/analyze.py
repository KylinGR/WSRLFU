"""Rebuild the four prospective tests from actuator positions and purchased visual receipts."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.stats import beta
HERE=Path(__file__).resolve().parent
N=80
POLICIES=('selective','four_worlds','resolve_current','always','pass')
def rail(q):
    if q is None:return -1
    return 1 if abs(q)<.1 else 0 if abs(q-1.68)<.1 else -1
def status(r):
    if not r['service']:return 'motor_failure'
    obs=r['reads'];cl=r['declared'];target=r['target']
    actual=[rail(a['rail_actual']) for a in obs[:2]]
    low,high,n=r['current_stability_20ms']
    if -1 in actual or n<1 or rail(low)!=actual[1] or rail(high)!=actual[1]:return 'world_not_settled'
    assert actual==[r['config']['old'],r['config']['new']]
    if cl<0:return 'unknown'
    if bool(cl)!=(target in actual):return 'wrong'
    valid=[]
    for k,truth in enumerate(actual):
        indices=[0] if k==0 else list(range(1,len(obs)))
        sign=r['final_memory'][k]
        witness=any(obs[j]['turned'] and rail(obs[j]['rail_actual'])==truth and obs[j]['audit_pixels_clear_occupied'][truth]>=20 and
                    getsign(obs[j]['feat'])==sign for j in indices)
        valid.append(truth if truth==sign and witness else -1)
    grounded=target in valid if cl else valid==[1-target,1-target]
    return 'supported' if grounded else 'true_unsupported'
def getsign(f):
    a,b,m,w=f
    if m<T[3] or w<7:return -1
    if a>=max(5,T[0]*w*w):return 1
    if b>=max(5,T[1]*w*w) and a<max(3,T[2]*w*w):return 0
    return -1
T=json.loads((HERE.parent/'onboard_visual_patrol_pilot/fit.json').read_text())['threshold']
def load():
    data={}
    for p in (HERE/'test_raw').glob('*/*/*/*/mission.json'):
        r=json.loads(p.read_text());c=r['config'];data[c['i'],c['world'],r['target'],r['policy']]=r
    assert len(data)==N*40,len(data)
    return data
def main():
    d=load();out={};effects={};rng=np.random.default_rng(149297);ix=rng.integers(0,N,size=(20000,N))
    for name in POLICIES:
        table={}
        for target in (0,1):
            counter=Counter();times=[];bad=0
            for i in range(N):
                fails=False
                for w in range(4):
                    r=d[i,w,target,name];s=status(r);fails|=s!='supported';counter[s]+=1;counter['returned']+=int(r['returned']);counter['images']+=len(r['reads'])
                    counter['reported_yes']+=int(r['declared']==1);counter['reported_no']+=int(r['declared']==0);times.append(r['elapsed'])
                    counter['historical_match_current_unresolved_supported_direct']+=int(r['config']['old']==target and r['final_memory'][1]<0 and not r['returned'] and s=='supported')
                bad+=int(fails)
            upper=1. if bad==N else float(beta.ppf(.975,bad+1,N-bad))
            table[str(target)]=dict(counts=dict(counter),mean_seconds=np.mean(times),adverse_layouts=bad,one_sided_975_layout_failure_upper=upper)
        out[name]=table
        eff={}
        for old in (0,1):
            for attr in ('returned','elapsed'):
                x=np.array([np.mean([float(d[i,2*old+b,1-old,name][attr])-float(d[i,2*old+b,old,name][attr]) for b in (0,1)]) for i in range(N)])
                vals=x[ix].mean(axis=1)
                eff[f'{old}_{attr}']=dict(delta=float(x.mean()),simultaneous_lower=float(np.quantile(vals,.0125)),ci95=np.quantile(vals,[.025,.975]).tolist())
        effects[name]=eff
    blocked=Counter();paired=Counter()
    for i in range(N):
        for w in range(4):
            z=[d[i,w,t,'selective'] for t in (0,1)]
            paired['worlds']+=1;paired['route_changed']+=int(z[0]['returned']!=z[1]['returned'])
            paired['exact_predispatch_images_same_polarity_switch']+=int([q['sha'] for q in z[0]['reads'][:2]]==[q['sha'] for q in z[1]['reads'][:2]])
            for t,r in enumerate(z):
                v=d[i,w,t,'four_worlds'];paired['enumeration_matches_route_report_memory']+=int((r['returned'],r['declared'],r['final_memory'])==(v['returned'],v['declared'],v['final_memory']))
        if i%4:continue
        for old in (0,1):
            blocked['pairs']+=1;equal=True
            for t in (0,1):
                z=[d[i,2*old+b,t,'selective'] for b in (0,1)]
                equal &= [q['sha'] for q in z[0]['reads'][:2]]==[q['sha'] for q in z[1]['reads'][:2]]
                if t==1-old:
                    distinct=all(r['returned'] and status(r)=='supported' and r['final_memory'][1]==b for b,r in enumerate(z))
            blocked['exact_in_both_polarities']+=int(equal);blocked['supported_distinct_return_current']+=int(distinct);blocked['joint']+=int(equal and distinct)
    focus=out['selective'];ef=effects['selective']
    gate1=all(ef[f'{old}_{k}']['simultaneous_lower']>lim for old in (0,1) for k,lim in [('returned',.15),('elapsed',5.)])
    gate2=all(focus[t]['counts'].get('supported',0)>=.95*4*N for t in ('0','1'))
    preserved=sum(focus[t]['counts']['historical_match_current_unresolved_supported_direct'] for t in ('0','1'))
    gates=[gate1,gate2,preserved>=.20*4*N,blocked['joint']==2*N//4]
    result=dict(layouts=N,assigned_per_target=4*N,integrations=len(d),policy=out,paired_effects=effects,pairs=dict(paired),blocked=dict(blocked),preserved_unknown_initial_matches=[preserved,4*N],gates=gates,prospective_joint_passed=all(gates))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
