from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent/'deferred_receipt_model'))
from planner import Arc
CONFIG=[(1,0,1,1,0),(2,0,1,1,.04),(3,0,1,'all',0),(1,1,1,1,0),(2,1,1,'all',.04),(4,1,1,1,0),(8,1,1,4,2),(16,2,1,4,.04),(32,2,.25,'all',0),(64,2,1,1,2),(128,3,.25,4,.04),(256,3,1,'all',0),(256,3,1,4,2)]

def generate(idx):
    sites,depth,frac,span,surcharge=CONFIG[idx-1];n=int(sites*frac);span=n if span=='all' else span
    groups=np.arange(n)//span; loctrees=[];weights=[]
    for root in range(2):
        wg=1+(np.arange(n)+3*root)%7;weights.append(wg/wg.sum()); forest=[]
        for i in range(n):
            rng=np.random.default_rng(712301+i*11+root);nodes=[]
            def make(depth):
                b=rng.uniform(.1,.65,2); m=rng.uniform(.35,.95,2)
                actions=[Arc('first',b[0],(m[0],)),Arc('second',b[1]+m[1],(-m[1],))]
                if depth:
                    f=rng.uniform(.02,.17);p=rng.uniform(.20,.8);l=make(depth-1);r=make(depth-1)
                    actions.append(Arc('preview',f,(0,),((p,l),(1-p,r))))
                nodes.append(actions);return len(nodes)-1
            make(depth);forest.append(nodes)
        loctrees.append(forest)
    return loctrees,groups,np.array(weights),np.array([0.,surcharge])

def quantities(idx):
    k,d,frac,span,_=CONFIG[idx-1]; n=int(k*frac);u=2
    for _ in range(d):u=2+u*u
    return int(u**n),n*2*(2**(d+1)-1)

def join(model):
    forest,groups,w,base=model;D=max(groups)+1;graph=[];roots=[]
    for r in range(2):
        ends=[]
        for i,nodes in enumerate(forest[r]):
            off=len(graph);g=groups[i]
            for options in nodes:
                out=[]
                for a in options:
                    s=np.zeros(D);s[g]=a.sources[0];out.append(Arc(a.name,a.fixed,tuple(s),tuple((p,j+off) for p,j in a.after)))
                graph.append(out)
            ends.append((w[r,i],len(graph)-1))
        roots.append(Arc('root'+str(r),base[r],(0.,)*D,tuple(ends)))
    return graph+[roots]

def eval_tree(nodes,x):
    v=[]
    for options in nodes:
        elems=[a.fixed+a.sources[0]*x+sum(p*v[j] for p,j in a.after) for a in options]
        v.append(np.minimum.reduce(elems))
    return v[-1]

def given(model,theta):
    fs,g,w,b=model
    return np.array([b[r]+sum(w[r,i]*eval_tree(node,theta[g[i]]) for i,node in enumerate(fs[r])) for r in range(2)])

def rollout(model,root,theta):
    trees,groups,_,_=model; counts=[]
    for i,tree in enumerate(trees[root]):
        x=theta[groups[i]];v=[];best=[]
        for actions in tree:
            costs=[a.fixed+a.sources[0]*x+sum(p*v[j] for p,j in a.after) for a in actions];k=int(np.argmin(costs));v.append(costs[k]);best.append(actions[k])
        j=len(tree)-1;steps=1;rng=np.random.default_rng(93101+i)
        while True:
            a=best[j];steps+=1
            if not a.after:break
            j=a.after[int(rng.random()>a.after[0][0])][1]
        counts.append(steps)
    return counts
