"""Independently enumerate all branches of small fixed and contingent dispatch games."""
from itertools import product
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from engine import ROOT,CORNERS,game,coef_at

class Bank:
    def __init__(self,options):self.policies={str(i):dict(root=a,coef=list(c)) for i,(a,c) in enumerate(options)}
    def get(self,x,restriction='*'):
        ids=[k for k,row in self.policies.items() if restriction=='*' or row['root']==restriction];k=min(ids,key=lambda i:coef_at(self.policies[i]['coef'],x));return k,np.array(self.policies[k]['coef'])
    def value(self,x,restriction='*'):return coef_at(self.get(x,restriction)[1],x)

def explicit(bank):
    ans={}
    costs=np.array([[coef_at(row['coef'],v) for v in CORNERS] for row in bank.policies.values()]);v=costs.min(axis=0)
    for action in sorted({'*',*(row['root'] for row in bank.policies.values())}):
        ids=[k for k,r in enumerate(bank.policies.values()) if action=='*' or r['root']==action];payload=costs[ids,:]-v; # dual finite LP with all columns, no best-response iteration
        bound=linprog([0.,0.,0.,0.,-1.],A_ub=np.c_[-payload,np.ones(len(ids))],b_ub=np.zeros(len(ids)),A_eq=[[1,1,1,1,0]],b_eq=[1],bounds=[(0,1)]*4+[(None,None)]);assert bound.success
        g=game(bank,action); assert abs(-bound.fun-g['value'])<1e-8 and len(g['support'])<=3
        ans[action]=dict(exhaustive=-bound.fun,computed=g['value'],support=len(g['support']))
    return ans

def run():
    # Every continuation below belongs to the same physical first move; each different completion admits an optimal continuation of that move.
    after=[np.array(x,float) for x in [[0,2,0],[0,0,2],[1,-1,-1]]];base=[('move',z) for z in after]+[('fallback',[2.,0,0])];three=explicit(Bank(base));assert three['*']['support']==3 and abs(three['move']['computed']-.5)<1e-8
    # Unfold a purchased binary archive read into all feedback policies, with source-dependent continuations.
    rng=np.random.default_rng(540101);worst=0.;n=0
    for i in range(30):
        x=rng.uniform(-1,1,(2,3,3));p=float(rng.uniform(.1,.9));m=[('read',p*x[0,a]+(1-p)*x[1,b]+[.1,0,0]) for a,b in product(range(3),repeat=2)]+[('pass',q) for q in x[0]];res=explicit(Bank(m));n+=len(res);worst=max(worst,max(abs(v['exhaustive']-v['computed']) for v in res.values()))
    out=dict(shared_first_move_optimal_everywhere=True,strict_three_support_fixture=three,random_contingent_full_or_restricted_comparisons=n,maximum_gap=worst);(ROOT/'fixture.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(out)
if __name__=='__main__':run()
