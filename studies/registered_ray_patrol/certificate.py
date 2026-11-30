"""Physical-checkpoint choice over selectively opened historical calibration records."""
from pathlib import Path
import collections,importlib.util,itertools,json
import numpy as np
from source import write
from evaluate import ROOT,TRAIN,category
spec=importlib.util.spec_from_file_location('grandtour_incidence',ROOT.parent/'grandtour_model_audits'/'model.py')
generic=importlib.util.module_from_spec(spec);spec.loader.exec_module(generic)

def features(a):
    return a['prior'][0],a['range'],a['mismatch'],a['agreement'][0]
def distance(a,b):
    x,r,d,c=a;y,s,e,f=b
    return int(bool(x)!=bool(y))+.5*int(x and y and x== -y)+abs(r-s)/5.5+abs(d-e)/.7+abs(c-f)/3
def model(rows):
    key=[];features_by=[];fresh=[];witness=[]
    for r in rows:
        if not r['menu'] or r['visit'] not in TRAIN:continue
        for a in r['menu']:
            key.append((r['visit'],r['query'],a['station']));features_by.append(features(a))
            fresh.append(a['paid'][0]);witness.append(r['current'][0])
    assert len(key)==len(set(key))==204
    return key,features_by,fresh,witness
def histogram(state):
    return dict(sorted(collections.Counter(state).items()))

def generic_roots(E,L,known,tie,mode):
    # Reuse the first-party general binary-incidence implementation verbatim, specialized
    # only in the physical checkpoint columns, their lower endpoints, and tie ordering.
    perm=[tie,1-tie];p=generic.Problem.__new__(generic.Problem);p.root=perm
    groups=collections.Counter();low=np.zeros(2,dtype=int)
    for i in E|L:
        x=(int(i in E),int(i in L));v=known.get(i)
        if v is None:groups[x]+=1
        else:low+=100*np.array(x,dtype=int)*v
    p.X=np.array([g for g in groups],int).T if groups else np.empty((2,0),dtype=int)
    p.X=p.X[perm];rem=np.array(list(groups.values()),int)
    return set(p.possible(low[perm],rem,mode)[0])

def solve(E,L,memory,callback,tie,method):
    full=E|L;common=E&L
    def bounds():
        if method=='independent' or (method=='independent_identity' and E!=L):a,b=E,L
        else:a,b=E-L,L-E
        diff=sum(memory[i] or 0 for i in a if i in memory)-sum(memory[i] or 0 for i in b if i in memory)
        return diff-sum(memory.get(i) is None for i in b),diff+sum(memory.get(i) is None for i in a)
    def cert():
        lo,hi=bounds()
        if lo>0 or (lo==0 and tie==0):return 0
        if hi<0 or (hi==0 and tie==1):return 1
        return None
    reads=0
    if method=='midpoint':
        return tie,False,0,len(full&memory.keys()),None
    hit=len(full&memory.keys());order=sorted(full-memory.keys(),key=lambda i:(i in common,i))
    if method=='full':
        for i in order:memory[i]=callback(i);reads+=1
    else:
        for i in order:
            if cert() is not None:break
            memory[i]=callback(i);reads+=1
    ans=cert()
    compare='separate' if method=='independent' or (method=='independent_identity' and E!=L) else 'shared'
    witness=generic_roots(E,L,memory,tie,compare)
    assert witness==({ans} if ans is not None else {0,1})
    return tie if ans is None else ans,ans is not None,reads,hit,(tuple(sorted(witness)))

def execute(rows,k,latent,scope,keep=False):
    ids,features_by,fresh,truth=model(rows)
    def oracle(i):
        if not fresh[i]:return 0
        if not truth[i] and latent:return None
        return int(fresh[i]==truth[i])
    candidates=[r for r in rows if r['visit'] not in TRAIN and r['menu']]
    candidates.sort(key=lambda r:(r['visit'],r['query']))
    seen={};record=[];domains={r['visit'] for r in rows if r['visit'] not in TRAIN}
    for row in candidates:
        support=[]
        for a in row['menu']:
            x=features(a);s=sorted(range(len(ids)),key=lambda j:(distance(x,features_by[j]),ids[j]))[:k];support.append(set(s))
        E,L=support;tie=0 if row['menu'][0]['range']<=row['menu'][1]['range'] else 1
        rec=dict(visit=row['visit'],query=row['query'],overlap=len(E&L),actions={})
        for method in ('full','independent','independent_identity','paired','midpoint'):
            token=None if scope=='cold' else (method,row['visit'] if scope=='visit' else '*')
            memory={} if token is None else seen.setdefault(token,{})
            action,cert,reads,hits,witness=solve(E,L,memory,oracle,tie,method)
            if method not in ['full','midpoint'] and cert:
                assert rec['actions']['full']['cert'] and action==rec['actions']['full']['action']
            if not latent and method not in ['full','midpoint']:
                assert cert and action==rec['actions']['full']['action']
            p=row['menu'][action]['paid'][0];g=row['current'][0]
            rec['actions'][method]=dict(action=action,cert=cert,reads=reads,already_cached=hits,physical=category(p,g))
        record.append(rec)
    def count(batch):
        coll={}
        for name in ('full','independent','independent_identity','paired','midpoint'):
            a=[r['actions'][name] for r in batch]
            coll[name]=dict(queries=sum(x['reads'] for x in a),certified=sum(x['cert'] for x in a),unknown_planning=sum(not x['cert'] for x in a),no_new_read=sum(x['reads']==0 for x in a),cache_matches=sum(x['already_cached'] for x in a),late=sum(x['action'] for x in a),disagrees_with_full=sum(x['action']!=r['actions']['full']['action'] for x,r in zip(a,batch)),physical=histogram(x['physical'] for x in a))
        return dict(jobs=len(batch),overlap_records=sum(r['overlap'] for r in batch),identical_supports=sum(r['overlap']==k for r in batch),zero_overlap=sum(not r['overlap'] for r in batch),methods=coll)
    out=dict(total=count(record),per_visit={v:count([r for r in record if r['visit']==v]) for v in sorted(domains)})
    return out,record
def main():
    rows=json.loads((ROOT/'measurements.json').read_text());out={};raw={}
    for k,latent in [(16,False),(8,False),(32,False),(16,True)]:
        key=f'k{k}_'+('latent' if latent else 'witness');out[key]={}
        for scope in ('cold','visit','global'):
            val,recs=execute(rows,k,latent,scope)
            out[key][scope]=val
            if k==16 and scope=='cold':raw[key]=recs
    write(ROOT/'certificate_results.json',out);write(ROOT/'certificate_decisions.json',raw)
if __name__=='__main__':main()
