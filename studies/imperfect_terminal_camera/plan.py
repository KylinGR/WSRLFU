"""Exact robust motion and terminal acceptance over unread confusion-row simplexes."""
from itertools import product
from pathlib import Path
from functools import lru_cache
import sys,json
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'deferred_receipt_model'))
from domains import native
from recourse import root_gap
from planner import exact
M=90.;TOL=1.e-8
A=('pass','wait','descend','side')
def file_rows(phase):
    data=json.loads((HERE/(phase+'_observations.json')).read_bytes())
    orig=json.loads((HERE.parent/'rgb_alias_option'/(phase+'_records.json')).read_bytes())
    by={(r['i'],r['g'],r['c'],r['path']):r for r in orig}
    for r in data['rows']:
        o=by[r['i'],r['g'],r['c'],r['p']]
        assert r['eligible']==o['source'] and r['ok']==o['ok'] and r['obs'][0]==o['obs']
        assert abs(r['seconds']-o['time'])<1.e-8
        r['side']=o['side'];r['front']=o['front']
    return data['rows'], data['profiles']

def source(p):
    return int(p.endswith('wait'))

def build_confusions(rows, mode):
    counts=np.zeros((2,2,6,3))
    for r in rows:
        if not (r['ok'] and r['eligible']):continue
        for j,obs in enumerate(r['obs']):
            counts[source(r['p']),r['c'],j,obs%3]+=1
    if mode=='clean':counts=counts[:,:,:1,:]
    if mode=='hidden':counts=counts.sum(axis=2,keepdims=True)
    assert np.all(counts.sum(axis=-1)>0)
    return counts/counts.sum(axis=-1,keepdims=True),counts.astype(int)

def loss_vector(c,accept,wrong):
    return np.array([float((0 if c==y else wrong) if accept[y] else M) for y in (0,1)]+[M])

def single_range(rows, known, p, wrong):
    """Optimal loss with two removable endorsements, for one camera context."""
    weights=[1-p,p]
    risks=[]
    for mask in product((False,True),repeat=2):
        cost=np.array([weights[c]*loss_vector(c,mask,wrong) for c in (0,1)])
        risks.append(cost)
    knownpart=np.array([sum(v[c]@rows[c] for c in (0,1) if known[c]) for v in risks])
    unknown=[c for c in (0,1) if not known[c]]
    if not unknown:return (float(knownpart.min()),)*2
    low=min(b+sum(v[c].min() for c in unknown) for b,v in zip(knownpart,risks))
    # Maximize the lower envelope of the four eligible final accept/reject
    # rules subject to the simplex for every unread confusion vector.
    n=len(unknown)*3
    eq=np.zeros((len(unknown),n+1))
    for j in range(len(unknown)):eq[j,j*3:(j+1)*3]=1
    mat=[np.r_[-np.concatenate([v[c] for c in unknown]),1.] for v in risks]
    sol=linprog(np.r_[np.zeros(n),-1.],A_ub=mat,b_ub=knownpart,A_eq=eq,b_eq=np.ones(len(unknown)),
                bounds=[(0,1)]*n+[(None,None)],method='highs')
    assert sol.success
    return float(low),float(-sol.fun)

class Model:
    def __init__(self, graph, rows, common, wrong):
        self.graph=graph;self.table=rows;self.common=common;self.wrong=wrong
        self.class_order=(1,0) if common>.5 else (0,1)
        self.order=tuple(2*s+c for c in self.class_order for s in (1,0))
    @lru_cache(None)
    def box(self,mask):
        a=[]
        for s in (0,1):
            seen=[mask[2*s],mask[2*s+1]]
            opts=[single_range(self.table[s,:,j,:],seen,self.common,self.wrong) for j in range(self.table.shape[2])]
            a.append(np.mean(opts,axis=0))
        return tuple(v[0] for v in a),tuple(v[1] for v in a)
    @lru_cache(None)
    def root(self,h,mask):
        lo,hi=self.box(mask)
        vals=exact(self.graph,(np.asarray(lo)+hi)/2,h)[-1]
        choices=[]
        for pick in np.flatnonzero(vals<=vals.min()+TOL):
            a=self.graph[h][pick].name
            regs=[root_gap(self.graph,h,pick,b,lo,hi) for b in range(len(vals)) if b!=pick]
            choices.append((a,max([0.,*regs])))
        return next((case for case in choices if case[1]<=TOL),choices[0])
    def certificate(self,h,mask):
        seen=list(mask);opened=[]
        while True:
            a,r=self.root(h,tuple(seen))
            if r<=TOL:return a,tuple(seen),opened
            i=next(i for i in self.order if not seen[i])
            seen[i]=1;opened.append(i)
    def sign_bounds(self,s,y,j,mask):
        # Compare W*wrong probability with M*total candidate probability.
        w=(1-self.common,self.common);lo=hi=0.
        for c in (0,1):
            d=w[c]*((0. if c==y else self.wrong)-M)
            if mask[2*s+c]:
                q=self.table[s,c,j,y];lo+=d*q;hi+=d*q
            else:
                lo+=min(0.,d);hi+=max(0.,d)
        return lo,hi
    def terminal(self,s,y,j,mask,eligible):
        if not eligible or y<0:return -1,mask,[]
        seen=list(mask);opened=[]
        while True:
            lo,hi=self.sign_bounds(s,y,j,seen)
            if hi < -TOL:return y,tuple(seen),opened
            if lo >= -TOL:return -1,tuple(seen),opened
            i=next(i for i in self.order if i//2==s and not seen[i])
            seen[i]=1;opened.append(i)

def compile_plan(model):
    subset={}
    full=(1,1,1,1);empty=(0,0,0,0)
    for mask in product((0,1),repeat=4):
        lo,hi=model.box(mask);a,reg=model.root(2,mask)
        ql=exact(model.graph,lo,2)[-1];qh=exact(model.graph,hi,2)[-1]
        cut=min(max([0.,*(qh[k]-ql[b] for b in range(len(qh)) if b!=k)]) for k in range(len(qh)))
        subset[''.join(map(str,mask))]={'root':a,'regret':reg,'ordinary_upper':float(cut),'source_cost_box':[lo,hi]}
    bank={}
    for name,mask in [('full',full),('partial',empty)]:
        a,mask0,paid=model.certificate(2,mask);side={}
        for o in (0,1):
            if a=='side':tag,mask1,paid1=model.certificate(o,mask0)
            else:tag,mask1,paid1=a,mask0,[]
            permitted=tag in ('descend','s_descend') or (tag=='s_wait' and o==1)
            end={}
            for j,y in product(range(model.table.shape[2]),(-1,0,1)):
                z,mask2,new=model.terminal(source(tag),y,j,mask1,permitted)
                end[f'{j}/{y}']={'label':z,'new_model_rows':new}
            side[str(o)]={'path':tag,'side_rows':paid1,'terminal':end}
        bank[name]={'root':a,'front_rows':paid,'side':side}
    def smallest(field):
        candidates=[sum(map(int,k)) for k,v in subset.items() if v[field]<=TOL]
        return min(candidates)
    return {'plans':bank,'subsets':subset,'min_robust':smallest('regret'),'min_ordinary':smallest('ordinary_upper')}

def fit_all():
    rows,prof=file_rows('fit');graph,_,_=native()
    for r in rows:
        eligible=r['p'] in ('descend','s_descend') or (r['p']=='s_wait' and r['side']==1)
        assert r['ok'] and r['eligible']==eligible
    output={}
    for mode,p,w in product(('hidden','informed','clean'),(.5,.875),(90.,180.,360.)):
        tbl,counts=build_confusions(rows,mode)
        z=compile_plan(Model(graph,tbl,p,w))
        z['confusion_counts']=counts.tolist();z['profile_labels']=prof if mode=='informed' else [mode]
        output[f'{mode}/{p}/{int(w)}']=z
    return output

if __name__=='__main__':
    (HERE/'fit_plans.json').write_text(json.dumps(fit_all(),indent=2,sort_keys=True)+'\n')
