"""Preregistered action, abstention and sensitivity estimates on one new cohort."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'priority_patrol'
sys.path.insert(0,str(OLD))
from contracts import ORDERS, reply, observations, physical_answer

P=.25
F=120.
DIR=('up','down')
ORD=tuple(ORDERS)
PRIMARY=('up relative value high-origin minus low-origin need',
         'down relative value high-origin minus low-origin need','route-by-priority interaction',
         'up conditional return difference','down conditional return difference',
         'up successful abstention difference','down successful abstention difference')
SECONDARY=('up lowest early-pass','up highest early-pass','down lowest early-pass','down highest early-pass',
           'adaptive minus nominal','shared minus nominal','shared minus adaptive')

def docs(folder):
    paths=sorted(folder.glob('layout_*.json'))
    assert len(paths)==320
    return [json.loads(x.read_bytes()) for x in paths]

def compute(data):
    costs=np.zeros((len(data),2,2,2))
    work=np.zeros((len(data),2,2,7))
    for i,ep in enumerate(data):
        for r,d in enumerate(DIR):
            e,s,h=[ep['rows'][d+'_'+k] for k in ('early','pass','return')]
            reached=next(x['ok'] for x in s['events'] if x['event']=='dispatch')
            origin=0 if r==0 else 4
            for j,label in enumerate(ORD):
                order=ORDERS[label]
                truth=physical_answer(ep['config']['world'],order)
                visit=bool(reached and reply(s['receipts'],order) is None)
                selected=h if visit else s
                correct=reply(selected['receipts'],order)==truth
                ok=selected['service'] and correct
                unknown=observations(selected['receipts'])[origin:origin+2]==(-1,-1)
                work[i,r,j]=(reached,visit,visit and selected['service'],selected['service'],ok,
                              ok and unknown,reply(selected['receipts'],order) is not None and not correct)
                for a,r0,r1 in ((0,s,selected),(1,e,e)):
                    ans=reply(r1['receipts'],order)
                    costs[i,r,j,a]=(1-P)*(r0['seconds']+F*(not r0['service']))+P*(
                        r1['seconds']+F*(not r1['service'] or ans!=truth))
    return costs,work

def lookup(d,j,h):
    return '%s/%s/%.1f'%(d,j,h)

def fit():
    if (HERE/'lock.json').exists(): raise RuntimeError('Training table is frozen')
    data=docs(OLD/'test_raw');cost,_=compute(data)
    heights=np.array([x['config']['height'] for x in data])
    policy={};shared={}
    for h in (2.4,2.7,3.):
        z=cost[heights==h].mean(0)
        for r,d in enumerate(DIR):
            shared[lookup(d,'shared',h)]=int(z[r,:,1].mean()<z[r,:,0].mean()-1e-12)
            for j,name in enumerate(ORD):
                policy[lookup(d,name,h)]=int(z[r,j,1]<z[r,j,0]-1e-12)
    files=sorted((OLD/'test_raw').glob('layout_*.json'))
    aggregate=sha256(''.join(sha256(f.read_bytes()).hexdigest() for f in files).encode()).hexdigest()
    return {'action_codes':{'0':'pass','1':'early'},'source_n':len(data),'source_ordered_sha256':aggregate,
            'height_route_order':policy,'height_route_shared':shared,
            'height_counts':{str(h):int(sum(heights==h)) for h in (2.4,2.7,3.)}}

def inference(means,contrib,world,seed,names):
    st=np.empty_like(contrib)
    for w in range(64):
        ix=world==w
        assert ix.sum()==5
        st[ix]=(contrib[ix]-contrib[ix].mean(0))*np.sqrt(5/4)
    norm=np.linalg.norm(st,axis=0)
    rng=np.random.default_rng(seed)
    sup=[]
    for _ in range(100):
        weights=2*rng.integers(0,2,(200,len(st)))-1
        sup.extend(np.max(abs(weights@st)/np.where(norm>1e-12,norm,np.inf),axis=1))
    critical=float(np.quantile(sup,.95))
    se=norm/len(st)
    return {'critical':critical,'estimates':{name:{'point':float(mu),'se':float(s),'lo':float(mu-critical*s),
            'hi':float(mu+critical*s)} for name,mu,s in zip(names,means,se)}}

def evaluate():
    data=docs(HERE/'test_raw')
    table=json.loads((HERE/'study_decisions.json').read_text())
    cost,work=compute(data)
    n=len(data);world=np.array([x['config']['world'] for x in data])
    delta=cost[:,:,:,1]-cost[:,:,:,0]
    up=delta[:,0,1]-delta[:,0,0]
    down=delta[:,1,0]-delta[:,1,1]
    cols=[up,down,up+down];vals=[x.mean() for x in cols]
    for r in range(2):
        den=work[:,r,r,0]
        num=work[:,r,r,1]-work[:,r,1-r,1]
        mu=num.sum()/den.sum()
        vals.append(mu);cols.append((num-mu*den)/den.mean())
    for r in range(2):
        y=work[:,r,1-r,5]-work[:,r,r,5]
        vals.append(y.mean());cols.append(y)
    primary=inference(vals,np.array(cols).T,world,1277950001,PRIMARY)
    actions={k:np.zeros((n,2,2),dtype=int) for k in ('adaptive','shared','nominal')}
    for i,ep in enumerate(data):
        h=ep['config']['height']
        for r,d in enumerate(DIR):
            for j,o in enumerate(ORD):
                actions['nominal'][i,r,j]=int(r==j)
                actions['adaptive'][i,r,j]=table['height_route_order'][lookup(d,o,h)]
                actions['shared'][i,r,j]=table['height_route_shared'][lookup(d,'shared',h)]
    prices={k:np.take_along_axis(cost,a[:,:,:,None],axis=3)[:,:,:,0].mean((1,2)) for k,a in actions.items()}
    changes=[prices['adaptive']-prices['nominal'],prices['shared']-prices['nominal'],prices['shared']-prices['adaptive']]
    sc=np.column_stack([delta.reshape(n,4),*changes])
    secondary=inference(sc.mean(0),sc,world,1277950002,SECONDARY)
    cell={}
    metrics=('dispatch','return_chosen','return_then_physical_finish','physical_finish','correct_supported_service',
             'correct_supported_service_origin_unknown','wrong_supported_answers')
    for r,d in enumerate(DIR):
        for j,o in enumerate(ORD):
            co=work[:,r,j].sum(0)
            cell[d+'/'+o]={'assigned':n,**{k:int(v) for k,v in zip(metrics,co)},
                'return_fraction_assigned':co[1]/n,'return_fraction_reached':co[1]/co[0],
                'successful_abstention_per_issued':co[5]/n,'successful_issued_abstention_per_shift':P*co[5]/n,
                'early_bill':float(cost[:,r,j,1].mean()),'pass_bill':float(cost[:,r,j,0].mean())}
    fail=Counter(row['reason'] or 'unspecified' for ep in data for row in ep['rows'].values() if not row['service'])
    return {'N':n,'paths':6*n,'failed_paths':sum(fail.values()),'reasons':dict(fail),
            'primary':primary,'joint_primary_pass':all(x['lo']>0 for x in primary['estimates'].values()),
            'secondary':secondary,'method_bills':{k:float(v.mean()) for k,v in prices.items()},
            'method_disagreement':{k:int(np.sum(a!=actions['nominal'])) for k,a in actions.items()},
            'cells':cell}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('fit','evaluate'))
    a=parser.parse_args()
    if a.stage=='fit':
        x=fit();dest='study_decisions.json'
    else:
        from run import validate
        validate();x=evaluate();dest='results.json'
    (HERE/dest).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    print(json.dumps(x,indent=2))
