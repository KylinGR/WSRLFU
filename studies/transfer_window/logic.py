"""Allowed observations, field-assay grading and a finite empirical Bayes action-value comparator."""
from collections import defaultdict
from itertools import product
ERROR=180.;UNKNOWN=90.
ACTIONS=('pass','wait','descend')
def clear_preview(f):
    return f[2]>=2 and f[3]>=7 and f[4]>=max(7,.022*f[3]**2)
def certificate(f,lead):
    if clear_preview(f):return 'wait'
    return 'descend' if lead>=23.3 else 'pass'
def state(row):
    c=row['assignment'];pred=row['prediction']
    if not row['completed']:return 'motor_failure'
    if pred<0:return 'unknown'
    if pred!=c['cargo']:return 'wrong'
    q=next((q for q in row['receipts'] if q['kind']=='window'),None)
    return 'supported' if q and q['turned'] and q['source_pixels'][pred]>=20 and abs(q['rail'])<.10 else 'true_unsupported'
def initial_supported(r):
    q=r['receipts'][0]
    return r['completed'] and r['initial']==0 and q['turned'] and q['source_pixels'][2]>=20 and abs(q['rail']-1.68)<.10
def loss(r):
    s=state(r)
    if s=='supported' and initial_supported(r):return r['elapsed']
    return r['elapsed']+(ERROR if s in ('wrong','true_unsupported') else UNKNOWN)
def fit_bank(rows):
    by=defaultdict(list)
    for r in rows:
        a=r['action']
        if a not in ACTIONS:continue
        c=r['assignment'];q=next((q for q in r['receipts'] if q['kind']=='preview'),None)
        if q is None:continue
        individual=loss(r)
        for key in [(str(int(clear_preview(q['f']))),str(c['lead'])),('*',str(c['lead'])),('*','*')]:
            by[(key,a,c['cargo'])].append(individual)
    decisions={};cost={}
    for visual,schedule in product(('0','1','*'),('5.0','26.0','*')):
        key=(visual,schedule);g={}
        for action in ACTIONS:
            groups=[by[(key,action,b)] for b in (0,1)]
            if all(groups):g[action]=sum(sum(v)/len(v) for v in groups)/2
        if g:
            k='|'.join(key);cost[k]=g;decisions[k]=min(g,key=lambda a:(g[a],ACTIONS.index(a)))
    # Each neighbor is a full calibration nuisance layout, pairing both hidden
    # classes and each action. Whole-layout leave-one-out selects the smoothing.
    groups={}
    for r in rows:
        if r['action'] not in ACTIONS:continue
        c=r['assignment'];k=(c['layout'],c['lead'])
        g=groups.setdefault(k,{'i':c['layout'],'lead':c['lead'],'f':None,'out':{a:[] for a in ACTIONS}})
        q=next((q for q in r['receipts'] if q['kind']=='preview'),None)
        if q:g['f']=q['f']
        g['out'][r['action']].append(loss(r))
    bank=[dict(i=g['i'],lead=g['lead'],f=g['f'],out={a:sum(v)/len(v) for a,v in g['out'].items()}) for g in groups.values() if g['f'] is not None]
    scores={}
    for k in (1,3,5,7,11):
        v=[]
        for g in bank:
            a=neighbor(bank,g['f'],g['lead'],k,g['i']);v.append(g['out'][a])
        scores[str(k)]=sum(v)/len(v)
    k=min((1,3,5,7,11),key=lambda j:(round(scores[str(j)],8),-j))
    return {'joint_world_empirical_cost':cost,'action':decisions,'optimum_k':k,'lo_layout':scores,'bank':bank}
def decision(model,f,lead,variant='bayes'):
    if variant=='bayes':return neighbor(model['bank'],f,lead,model['optimum_k'])
    d=model['action'];v=str(int(clear_preview(f))) if variant=='coarse' else '*';l=str(lead) if variant!='fixed' else '*'
    return d.get(v+'|'+l,d.get('*|'+l,d['*|*']))

def neighbor(bank,f,lead,k,exclude=None):
    def normalized(v):
        a,b,n,w,blue=v;den=max(1,w*w)
        return [a/den,b/den,min(4,n)/4.,w/64.,blue/den]
    q=normalized(f)
    rows=[]
    for b in bank:
        if b['lead']!=lead or b['i']==exclude:continue
        x=normalized(b['f']);dist=sum((xi-qi)**2 for xi,qi in zip(x,q));rows.append((dist,b['i'],b['out']))
    rows.sort(key=lambda r:(r[0],r[1]))
    # Include all distance ties at the boundary. This matters for a blank view.
    lim=rows[min(len(rows),k)-1][0];selected=[x[2] for x in rows if x[0]<=lim+1.e-14]
    return min(ACTIONS,key=lambda a:(sum(v[a] for v in selected)/len(selected),ACTIONS.index(a)))
