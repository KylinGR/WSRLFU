"""Fit RGB-only reading thresholds and solve the two-action calibrated finite-world comparison."""
import json
from itertools import product
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ERROR=120.;UNKNOWN=80.
class Reader:
    def __init__(self,threshold):self.t=threshold
    def __call__(self,f):
        orange,blue,n,w=f;alpha,beta,epsilon,nmin=self.t
        if n<nmin or w<7:return -1
        if orange>=max(5.,alpha*w*w):return 1
        if blue>=max(5.,beta*w*w) and orange<max(3.,epsilon*w*w):return 0
        return -1
def code(f,reader):
    orange,blue,n,w=f;s=reader(f)
    if s<0:return 0 if n==0 else 1 if n==1 else 2
    top=(orange if s else blue)/max(1,w*w)
    return (5 if s==1 else 3)+int(top>=.14)
def grade_source(row,value):
    return bool(abs(row['rail_actual']-(0. if value else 1.68))<.10 and row['audit_pixels_clear_occupied'][value]>=20)
def fit():
    records=[];prices=[]
    for p in sorted((HERE/'fit_raw').glob('*/*/always/mission.json')):
        r=json.loads(p.read_text());other=json.loads((p.parent.parent/'no_return'/'mission.json').read_text())
        if r['service'] and other['service']:prices.append(r['elapsed']-other['elapsed'])
        if r['service'] and len(r['reads'])==3:records.append(r)
    if not records:raise RuntimeError('No complete calibration trajectories')
    photos=[(obs,int(r['config']['old'] if k==0 else r['config']['new'])) for r in records for k,obs in enumerate(r['reads'])]
    candidates=[]
    for t in product((.03,.045,.07,.10),(.025,.04,.07,.1),(.01,.015,.025),(2,3)):
        exposed=[];pred=Reader(t)
        for obs,truth in photos:
            s=pred(obs['feat'])
            if s>=0:exposed.append(s==truth and grade_source(obs,s))
        errors=len(exposed)-sum(exposed);rate=errors/max(1,len(exposed))
        candidates.append((int(rate>.02),rate if rate>.02 else 0.,-len(exposed),errors,t))
    chosen=min(candidates);reader=Reader(chosen[-1]);bank=[]
    for r in records:
        sg=[reader(o['feat']) for o in r['reads']];obs=[code(o['feat'],reader) for o in r['reads']]
        truth=r['config']['new']
        bank.append(dict(old=r['config']['old'],current=truth,code=obs,valid=[int(grade_source(o,truth)) for o in r['reads'][1:]],sign=sg))
    out=dict(threshold=chosen[-1],fit_observations=len(photos),accepted_fit=-chosen[2],unlicensed_fit=chosen[3],
             eligible_fit_routes=len(records),trip_price=float(np.mean(prices)),bank=bank)
    (HERE/'fit.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print({k:v for k,v in out.items() if k!='bank'})
def similarity(a,b):
    if a==b:return 1.
    if a<3 and b<3:return .33
    if a>=3 and b>=3 and (a<5)==(b<5):return .45
    return .04
class Planner:
    def __init__(self,model,name):
        self.name=name;self.reader=Reader(model['threshold']);self.bank=model['bank'];self.cost=model['trip_price']
        self.code=np.array([x['code'] for x in self.bank]);self.gold=np.array([x['current'] for x in self.bank]);self.valid=np.array([x['valid'] for x in self.bank],bool)
        w=np.array([2*x['old']+x['current'] for x in self.bank]);self.mass=np.array([.25/(w==k).sum() for k in w])
    def posterior(self,codes):
        w=self.mass.copy()
        for j,c in enumerate(codes):w*=np.array([similarity(x,c) for x in self.code[:,j]])
        return w/w.sum()
    def stop(self,w,signs):
        choices=[(UNKNOWN,-1)]
        for a in (0,1):
            allowed=self.gold==a
            if self.name=='bayes':
                licensed=np.zeros(len(w),bool)
                for j,s in enumerate(signs):
                    if s==a:licensed|=self.valid[:,j]
                allowed=allowed&licensed
            choices.append((ERROR*float(w@(~allowed)),a))
        return min(choices,key=lambda t:(round(t[0],10),t[1]))
    def __call__(self,early,far):
        codes=[code(f,self.reader) for f in (early,far)];w=self.posterior(codes);first=self.reader(far)
        direct,report=self.stop(w,[first]);expected=self.cost
        for late in range(7):
            prob=float(w@(self.code[:,2]==late))
            if not prob:continue
            conditional=w*(self.code[:,2]==late);conditional/=conditional.sum()
            s=-1 if late<3 else int(late>=5)
            expected+=prob*self.stop(conditional,[first,s])[0]
        return expected<direct,report
    def after(self,early,far,late):
        codes=[code(f,self.reader) for f in (early,far,late)]
        w=self.posterior(codes[:2]);mask=self.code[:,2]==codes[2]
        if np.any(mask):w=w*mask;w/=w.sum()
        else:w=self.posterior(codes)
        return self.stop(w,[self.reader(far),self.reader(late)])[1]
if __name__=='__main__':fit()
