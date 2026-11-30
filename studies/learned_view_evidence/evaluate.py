"""Visit-wise logical evaluation, with literal paid-prefix dispatch separately from the truth evaluator."""
import argparse
from collections import Counter
from functools import lru_cache
from fractions import Fraction
import gzip
from itertools import product
import json
from math import ceil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
NAMES=('chair','sofa','toilet')
ORDERS=((0,1,2),(2,1,0))
CHANNELS=('context','target','raw','blind','phase')
RISKS=('truth','provenance','atomic')
ALPHAS=(.05,.1,.2)
STATES=('supported','true_unsupported','wrong','indeterminate_truth','abstain')
def load(part):
    return [json.loads(l) for l in (HERE/(part+'_values.jsonl')).read_text().splitlines()]
@lru_cache(None)
def possibilities(gold,order):
    complete=product(*[([0,1] if x<0 else [x]) for x in gold])
    return {next((j for j in order if w[j]),3) for w in complete}
def requirements(a,order):
    return order if a==3 else order[:order.index(a)+1]
def check(row,cat,order,a):
    if a is None:return 'abstain'
    states=tuple(r[cat] for r in row['gold']);possible=possibilities(states,order)
    if a not in possible:return 'wrong'
    if possible!={a}:return 'indeterminate_truth'
    needed=requirements(a,order)
    proof=all(states[j]==int(a==j) and (a!=j or row['iou'][j][cat]>=.5) for j in needed)
    return 'supported' if proof else 'true_unsupported'
def entrance(row,ch):
    d=row['channels'][ch];sg=d['sign'];grade=d['grade'];max_fail=[-1,-1,-1]
    for c in range(3):
        for j in range(3):
            s=sg[j][c];g=grade[j][c]
            if s<0:continue
            if row['gold'][j][c]!=s or (s==1 and row['iou'][j][c]<.5):
                max_fail[2]=max(max_fail[2],g)
        for order in ORDERS:
            needed=[];answer=3
            for j in order:
                if sg[j][c]<0:answer=None;break
                needed.append(grade[j][c])
                if sg[j][c]==1:answer=j;break
            if answer is None:continue
            val=check(row,c,order,answer);limited=min(needed)
            if val in ('wrong','indeterminate_truth'):max_fail[0]=max(max_fail[0],limited)
            if val!='supported':max_fail[1]=max(max_fail[1],limited)
    assert max_fail[0]<=max_fail[1]<=max_fail[2]
    return [m+1 for m in max_fail]
def cut(scores,alpha):
    rank=ceil((len(scores)+1)*(1-Fraction(str(alpha))))
    return sorted(scores)[rank-1] if rank<=len(scores) else 1001
def purchase(row,ch,cutoff,cat,order,schedule):
    # Observation values are disclosed only inside the buy operation.
    if cutoff==1001 and schedule!='full':return [],[],None
    signs=row['channels'][ch]['sign'];grades=row['channels'][ch]['grade']
    trail=[];observed={};paid_signs=[]
    for k in (order if schedule=='priority' else ORDERS[0]):
        trail.append(k);observed[k]=signs[k][cat] if grades[k][cat]>=cutoff else -1
        paid_signs.append(observed[k])
        if schedule=='full' and len(trail)<3:continue
        blocked=False;unknown=False
        for j in order:
            if j not in observed:blocked=True;break
            if observed[j]<0:unknown=True;break
            if observed[j]>0:return trail,paid_signs,j
        if unknown:return trail,paid_signs,None
        if not blocked:return trail,paid_signs,3
    return trail,paid_signs,None
def counts(rows,ch,cutoff,schedule,collect=False):
    total=Counter();per=[Counter() for _ in NAMES];clusters=[];events=[];country=[]
    for r in rows:
        c=Counter();vbad=False
        for i,name in enumerate(NAMES):
            for o,order in enumerate(ORDERS):
                trail,paid,a=purchase(r,ch,cutoff,i,order,schedule)
                status=check(r,i,order,a)
                st=Counter({status:1,'questions':1,'reads':len(trail),'reported':int(a is not None),
                            'positive_reports':int(a is not None and a!=3),'negative_reports':int(a==3),
                            'at_least_two_bought':int(len(trail)>=2),'supported_after_two_plus':int(status=='supported' and len(trail)>=2),
                            'supported_named':int(status=='supported' and a!=3),'supported_none':int(status=='supported' and a==3),
                            'supported_named_after_two_plus':int(status=='supported' and a!=3 and len(trail)>=2)})
                c.update(st);per[i].update(st)
                vbad|=status not in ('supported','abstain')
                if collect:events.append(dict(visit=r['visit_id'],category=name,order=('earliest','latest')[o],path=trail,sign=paid,answer=a,outcome=status))
        c['deployed_visit_fail']=int(vbad);total.update(c)
        clusters.append([c['supported'],c['supported_after_two_plus'],c['reads'],c['deployed_visit_fail']])
    return {'total':dict(total),'per_class':{x:dict(d) for x,d in zip(NAMES,per)}},np.asarray(clusters),events
def calibrate():
    from lock_experiment import verify
    verify()
    rows=load('calibration');assert len(rows)==383
    outputs={}
    for m in CHANNELS:
        vals=np.asarray([entrance(r,m) for r in rows]);outputs[m]={}
        for a in ALPHAS:outputs[m][str(a)]={name:int(cut(vals[:,i],a)) for i,name in enumerate(RISKS)}
    (HERE/'cutoffs.json').write_text(json.dumps(outputs,indent=2,sort_keys=True)+'\n')
    import hashlib
    (HERE/'calibration.sha256').write_text(hashlib.sha256((HERE/'cutoffs.json').read_bytes()).hexdigest()+'  cutoffs.json\n')
def run():
    from lock_experiment import verify
    verify()
    import hashlib
    assert hashlib.sha256((HERE/'cutoffs.json').read_bytes()).hexdigest()==(HERE/'calibration.sha256').read_text().split()[0]
    rows=load('test');assert len(rows)==383
    settings=json.loads((HERE/'cutoffs.json').read_text());output={'methods':{},'cluster_contrasts':{},'source':{}}
    events=[];paired={};learned={}
    for part in ('calibration','test'):
        rs=load(part);output['source'][part]={'visits':len(rs),'unknown_rgb_frames':sum(sum(r['missing']) for r in rs),
                                              'gold_category':{k:dict(Counter(str(f[j]) for r in rs for f in r['gold'])) for j,k in enumerate(NAMES)}}
    for m in CHANNELS:
        output['methods'][m]={}
        vals=np.asarray([entrance(r,m) for r in rows])
        for alpha in ALPHAS:
            section={}
            for name,cutoff in {**settings[m][str(alpha)],'uncalibrated':0}.items():
                key=(m,cutoff)
                if key not in learned:
                    res={}
                    for schedule in ('priority','chronological','full'):
                        c,arrays,history=counts(rows,m,cutoff,schedule,collect=schedule=='priority')
                        res[schedule]=c
                        if schedule=='priority':arr=arrays;hist=history
                    learned[key]=(res,arr,hist)
                res,arr,hist=learned[key]
                section[name]={'threshold':cutoff,'family_fail_truth_provenance_atomic':(vals>cutoff).sum(axis=0).tolist(),'schedules':res}
                if alpha==.05 and name in RISKS:
                    events.extend(dict(channel=m,risk=name,**v) for v in hist)
                    paired[(m,name)]=arr
            output['methods'][m][str(alpha)]=section
    output['all_unknown']={'visits':len(rows),'questions':len(rows)*6,'reads':0,'supported':0,'unlicensed':0,'abstain':len(rows)*6}
    rng=np.random.default_rng(731576);ids=rng.integers(0,len(rows),size=(10000,len(rows)))
    a=paired[('context','provenance')]
    for m in ('raw','target','blind','phase'):
        diff=a[:,0]-paired[(m,'provenance')][:,0]
        output['cluster_contrasts'][m]={'supported_questions_difference':int(diff.sum()),'supported_fraction_difference':float(diff.mean()/6),
                    'paired_bootstrap_95':[float(x) for x in np.quantile(diff[ids].mean(axis=1)/6,[.025,.975])]}
    (HERE/'results.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    with (HERE/'traces.jsonl.gz').open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g:
        for v in events:g.write((json.dumps(v,separators=(',',':'))+'\n').encode())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('calibrate','run'));a=p.parse_args()
    (calibrate if a.stage=='calibrate' else run)()
