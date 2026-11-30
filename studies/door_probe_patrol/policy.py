"""Belief planning for two optional inspections on complete empirical motion histories."""
from collections import defaultdict,Counter
from itertools import product
import json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
DIRECT=('pass','wait','descend')
CHECKS=('side','probe')
ORDERS=('signed','forecast')
PROFILE={'quiet':[.125,.125],'mixed':[.5,.5],'busy':[.875,.875],'class_dependent':[.25,.75]}
MODES=('adaptive','one_check','mask_last','mask_gate','mask_side','direct')
def key(h):return '/'.join(str(x) for x in h)
def mask(mode,checks,action,value):
    return -2 if (mode=='mask_last' and checks) or (mode=='mask_gate' and action=='probe') or (mode=='mask_side' and action=='side') else value
def price(row,y,order):
    if y<0 or not row['ok']:return 90.
    return 0. if y==row['c'] and (order=='forecast' or (row['source'] and row['obs']==y)) else 180.
def weight(tree,profile,prior):
    z=tree['pass'];p=profile[z['c']]
    return (prior if z['c'] else 1-prior)*(p if z['late'] else 1-p)
def collect(split):
    rows=[]
    for path in sorted((HERE/(split+'_native')).glob('*/*/episode.json')):
        z=json.loads(path.read_bytes());c=z['config'];world=(c['i'],c['shutter'],c['cargo'],c['late'])
        rows.append((world, '_'.join(z['assigned_path']),dict(i=c['i'],g=c['shutter'],c=c['cargo'],late=c['late'],front=z['front'],
            side=z['side'],probe=z['probe'],obs=z['obs'],source=z['source'],ok=z['ok'],time=z['time'])))
    bank=defaultdict(dict)
    for world,p,r in rows:bank[world][p]=r
    assert all(len(t)==15 for t in bank.values())
    return [bank[k] for k in sorted(bank)]
def cue(tree,checks,a):
    return tree['_'.join((*checks,a,'pass'))][a]
def train(bank,profile,prior,order,mode):
    chosen={};risk={};weights=[weight(t,profile,prior) for t in bank]
    def node(h,checks,ids):
        values={}
        for a in DIRECT:
            tag='_'.join((*checks,a));s=0.
            groups=defaultdict(list)
            for i in ids: groups[bank[i][tag]['obs']].append(i)
            for obs,ii in groups.items():
                costs={y:sum(weights[i]*price(bank[i][tag],y,order) for i in ii) for y in (-1,0,1)}
                y=min(costs,key=costs.get);chosen[key((*h,a,obs))]=y
                s+=costs[y]+sum(weights[i]*bank[i][tag]['time'] for i in ii)
            values[a]=s
        if mode!='direct' and (mode!='one_check' or not checks):
            for a in CHECKS:
                if a in checks:continue
                groups=defaultdict(list)
                for i in ids:
                    o=mask(mode,checks,a,cue(bank[i],checks,a));groups[o].append(i)
                values[a]=sum(node((*h,a,o),(*checks,a),ii) for o,ii in groups.items())
        a=min(values,key=values.get);chosen[key(h)]=a;risk[key(h)]={k:v/sum(weights[i] for i in ids) for k,v in values.items()}
        return values[a]
    groups=defaultdict(list)
    for i,t in enumerate(bank):groups[t['pass']['front']].append(i)
    for f,ids in groups.items():node((f,),(),ids)
    return {'mode':mode,'action':chosen,'q':risk}
def apply(tree,plan):
    checks=();h=(tree['pass']['front'],);act=plan['action'];mode=plan['mode']
    a=act.get(key(h),'pass')
    while a in CHECKS:
        o=mask(mode,checks,a,cue(tree,checks,a));h+=a,o;checks+=a,;a=act.get(key(h),'pass')
    tag='_'.join((*checks,a));row=tree[tag];y=act.get(key((*h,a,row['obs'])),-1)
    return row,y,checks,a
def evaluate(bank,plan,profile,prior,order):
    by=defaultdict(lambda:Counter());cnt=Counter();seq=Counter()
    for tree in bank:
        r,y,checks,a=apply(tree,plan);w=weight(tree,profile,prior);v=by[r['i']];v['mass']+=w
        v['loss']+=w*(r['time']+price(r,y,order));v['time']+=w*r['time']
        status='failure' if not r['ok'] else 'unknown' if y<0 else 'wrong' if y!=r['c'] else 'correct_without_source' if not r['source'] or y!=r['obs'] else 'supported'
        v[status]+=w;cnt[status]+=1;seq['_'.join((*checks,a))]+=1
        for k in CHECKS:v[k]+=w*(k in checks)
        v['both']+=w*(len(checks)==2)
    fields=('loss','time','supported','unknown','wrong','correct_without_source','failure','both','side','probe')
    ordered=[by[i] for i in sorted(by)]
    return dict(mean={k:float(np.mean([x[k]/x['mass'] for x in ordered])) for k in fields},counts=dict(cnt),routes=dict(seq),
      losses=[x['loss']/x['mass'] for x in ordered])
def interval(a,b):
    d=np.array(a)-np.array(b);rng=np.random.default_rng(1710900001)
    ids=np.concatenate([rng.choice(np.arange(j,len(d),3),(20000,len(np.arange(j,len(d),3))),replace=True) for j in range(3)],axis=1)
    return dict(mean=float(d.mean()),interval95=np.quantile(d[ids].mean(axis=1),[.025,.975]).tolist(),positive=int(np.sum(d>1.e-8)),n=len(d))
def save(file,obj):file.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
