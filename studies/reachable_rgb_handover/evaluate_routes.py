"""Audit alternative actual witnesses at reachable handovers on one recorded route."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import ceil, floor
from pathlib import Path
import json
import numpy as np
from scipy.stats import hypergeom

HERE=Path(__file__).resolve().parent
CONTROLLERS=('context','target','raw','blind')
LOSSES=('truth','reachable','all_subsets','inventory')
QUERIES=('exists','first')
AVAILABLE=(3,7)


def write(name,value):
    (HERE/name).write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')


def load(part):
    return [json.loads(line) for line in (HERE/(part+'_values.jsonl')).read_text().splitlines()]


@lru_cache(maxsize=None)
def reference(gold,query):
    worlds=product(*[([0,1] if s<0 else [s]) for s in gold])
    if query=='exists':
        return set(int(any(w)) for w in worlds)
    return set(next((i for i,v in enumerate(w) if v),3) for w in worlds)


def answer(sign,grades,threshold,mask,query):
    bought=[i for i in range(3) if mask & (1<<i)]
    state=[sign[i] if i in bought and grades[i]>=threshold else -1 for i in range(3)]
    if query=='exists':
        pos=[i for i in bought if state[i]==1]
        if pos:
            witness=max(pos,key=lambda i:(grades[i],-i))
            return 1,(witness,)
        return (0,(0,1,2)) if state==[0,0,0] else (None,())
    for i,value in enumerate(state):
        if value<0:return None,()
        if value:return i,tuple(range(i+1))
    return 3,(0,1,2)


def status(reply,query,sign,gold,overlap):
    value,witness=reply
    if value is None:return 'abstain'
    possible=reference(gold,query)
    if value not in possible:return 'wrong'
    if len(possible)>1:return 'indeterminate'
    ok=all(gold[i]==sign[i] and (sign[i]==0 or overlap[i]>=.5) for i in witness)
    return 'supported' if ok else 'true_unsupported'


def columns(row,ch,c):
    return ([s[c] for s in row['channels'][ch]['sign']],
            [g[c] for g in row['channels'][ch]['grade']],
            tuple(g[c] for g in row['gold']),[v[c] for v in row['iou']])


def scores(row,ch):
    last=[-1]*4
    for c in range(3):
        sign,grades,gold,overlap=columns(row,ch,c)
        for i,s in enumerate(sign):
            if s>=0 and (s!=gold[i] or (s==1 and overlap[i]<.5)):
                last[3]=max(last[3],grades[i])
        # With fixed signs and boxes every change of an accepted set occurs just
        # after an atom's integer grade. Audit the final level of each such band.
        for grade in sorted({0,1000,*[g for g in grades if g>=0]}):
            for mask in range(8):
                for q in QUERIES:
                    outcome=status(answer(sign,grades,grade,mask,q),q,sign,gold,overlap)
                    if outcome in ('supported','abstain'):continue
                    last[2]=max(last[2],grade)
                    if mask in AVAILABLE:
                        last[1]=max(last[1],grade)
                        if outcome!='true_unsupported':last[0]=max(last[0],grade)
    assert last==sorted(last),last
    return [g+1 for g in last]


def rank(n,m,procedure):
    if procedure=='marginal':return ceil((n+1)*.95)
    for r in range(n,0,-1):
        if hypergeom.cdf(r-1,n+m,n,floor(.05*m)+r)<=.05:return n+1-r
    return n+1


def calibrate():
    from register_new import verify
    verify()
    rows=load('calibration');assert len(rows)==378
    levels={ch:np.asarray([scores(row,ch) for row in rows]) for ch in CONTROLLERS}
    packet={}
    for kind in ('batch','marginal'):
        k=rank(len(rows),379,kind)
        packet[kind]={ch:{label:(int(np.sort(arr[:,i])[k-1]) if k<=len(rows) else 1001) for i,label in enumerate(LOSSES)} for ch,arr in levels.items()}
    write('calibration_packet.json',packet)
    (HERE/'calibration.sha256').write_text(sha256((HERE/'calibration_packet.json').read_bytes()).hexdigest()+'\n')


def buy(sign,grades,q,level,schedule):
    first=answer(sign,grades,level,3,q)
    if schedule=='full':return 3,answer(sign,grades,level,7,q)
    if first[0] is not None:return 2,first
    if level>1000:return 2,first
    for future in (0,1):
        hypot=answer(sign[:2]+[future],grades[:2]+[1000],level,7,q)
        if hypot[0] is not None:return 3,answer(sign,grades,level,7,q)
    return 2,first


def assess(rows,ch,level,schedule):
    totals=Counter();group=[];byq={}
    for row in rows:
        ok=Counter()
        for c in range(3):
            signs,grades,gold,overlap=columns(row,ch,c)
            for q in QUERIES:
                count,ans=buy(signs,grades,q,level,schedule)
                tag=status(ans,q,signs,gold,overlap)
                yes=ans[0] is not None and ((q=='exists' and ans[0]==1) or (q=='first' and ans[0]!=3))
                change=Counter({tag:1,'jobs':1,'reads':count,'early_supported':int(count==2 and tag=='supported'),
                                'supported_positive':int(yes and tag=='supported')})
                ok.update(change);byq.setdefault(q,Counter()).update(change)
        totals.update(ok);group.append(ok['supported'])
    return dict(totals),byq,np.array(group)


def evaluate():
    from register_new import verify
    verify()
    rows=load('test');assert len(rows)==379
    packet=json.loads((HERE/'calibration_packet.json').read_bytes())
    assert sha256((HERE/'calibration_packet.json').read_bytes()).hexdigest()==(HERE/'calibration.sha256').read_text().strip()
    res={};groups={};cache={}
    for ch in CONTROLLERS:
        arr=np.asarray([scores(row,ch) for row in rows])
        for kind,methods in packet.items():
            for loss,level in methods[ch].items():
                key=(ch,level)
                if key not in cache:
                    replay={}
                    for schedule in ('adaptive','full'):
                        t,byq,distribution=assess(rows,ch,level,schedule);replay[schedule]={'total':t,'by_query':dict(byq)}
                        if schedule=='adaptive':g=distribution
                    cache[key]=(replay,(arr>level).sum(axis=0).tolist(),g)
                replay,fails,g=cache[key]
                label='/'.join((kind,ch,loss));res[label]={'level':level,'visit_failures':fails,**replay};groups[label]=g
    boot=np.random.default_rng(451722).integers(0,len(rows),size=(10000,len(rows)))
    paired={}
    for loss in ('inventory','all_subsets','truth'):
        d=(groups['batch/context/reachable']-groups['batch/context/'+loss])/6
        paired[loss]=[float(d.mean()),*np.quantile(d[boot].mean(axis=1),[.025,.975]).tolist()]
    primary=res['batch/context/reachable']
    out={'visit_failures_order':LOSSES,'calibration_n':378,'test_m':379,'rank':{k:rank(378,379,k) for k in packet},
         'controller':res,'paired_context_service':paired,'source_failed_visits':sum(all(row['missing']) for row in rows),
         'joint_primary_pass': bool(primary['visit_failures'][1]<=18 and primary['adaptive']['total'].get('supported',0)>=.1*379*6 and paired['inventory'][1]>0)}
    write('results.json',out)
    print(out['joint_primary_pass'],primary['visit_failures'],primary['adaptive']['total'],paired)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('calibrate','test'));a=p.parse_args()
    (calibrate if a.action=='calibrate' else evaluate)()
