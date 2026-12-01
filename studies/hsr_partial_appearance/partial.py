"""Acquire just enough of an old receipt to reproduce a current visual decision."""
from __future__ import annotations
from collections import Counter
import numpy as np

BLOCKS=(slice(0,24),slice(24,48),slice(48,72),slice(72,77))
EPS=1e-9


class GroupStore:
    """Only register() sees an entire template; the decision actor only gets headers and grant()."""
    def __init__(self):
        self._blocks={}
        self._allowed=None

    def register(self,key,vector):
        vector=np.asarray(vector,float)
        assert len(vector)==77 and np.min(vector)>=0 and np.isclose(np.linalg.norm(vector),1)
        cells=[vector[s].copy() for s in BLOCKS]
        if key in self._blocks:
            assert all(np.array_equal(a,b) for a,b in zip(self._blocks[key],cells))
        else:self._blocks[key]=cells
        return [(float(g.sum()),float(np.linalg.norm(g-g.mean()))) for g in cells]

    def grant(self,key,g):
        if self._allowed is not None and (key,g) not in self._allowed:raise PermissionError((key,g))
        return self._blocks[key][g].copy()


def block_dot_bounds(x,moments):
    low=[];high=[]
    for part,(mass,dev) in zip(BLOCKS,moments):
        y=x[:,part]
        base=mass*y.mean(axis=1)
        spread=dev*np.linalg.norm(y-y.mean(axis=1)[:,None],axis=1)
        floor=np.maximum(base-spread,mass*y.min(axis=1))
        ceil=np.minimum(base+spread,mass*y.max(axis=1))
        low.append(np.maximum(0,floor-EPS)); high.append(np.minimum(1,ceil+EPS))
    return np.array(low),np.array(high)


def scores(dot,shape,gal,neg):
    old=.65*np.sqrt(np.maximum(0,1-np.clip(dot,0,1)))+.35*shape
    pos=np.minimum(old,gal)
    return pos+.30*np.maximum(0,.15-(neg-pos))


def definite(lo,hi,centers,cut):
    """Return a signed index, -1 for certified open, or None for more information."""
    if np.all(lo>cut+EPS):return -1
    j=int(np.argmin(hi))
    best_other=np.min(np.delete(lo,j)) if len(lo)>1 else np.inf
    if hi[j]+EPS>=best_other:return None
    far=np.linalg.norm(centers-centers[j],axis=1)>=.10
    if far.any():
        least=float(np.min(lo[far])); greatest=float(np.min(hi[far]))
        lowconf=lo[j]+.20*max(0,.15-(greatest-lo[j]))
        highconf=hi[j]+.20*max(0,.15-(least-hi[j]))
    else:lowconf,highconf=lo[j],hi[j]
    if highconf<cut-EPS:return j
    if lowconf>cut+EPS:return -1
    return None


class MemoryReader:
    def __init__(self, gallery, store, mode, funcs):
        self.gallery=gallery;self.names=np.array([g["name"] for g in gallery])
        self.store=store;self.mode=mode
        self.matrix,self.choose,self.minimum=funcs
        self.observed={}; self.past={};self.cold={};self.counts=Counter()
        self.used_headers=set();self.sealed=[];self.queries=[]
        self.current_lag=None

    def header(self,key,card):
        hdr=dict(name=card["name"],plane=card["plane"],xy=card["xy"],s=card["s"],source=key,
                 moments=self.store.register(key,card["h"]))
        self.sealed.append(key)
        return hdr

    def pick(self, cache, room,date,card,cut):
        keys=[p for p in sorted(cache) if len(cache[p]["center"])]
        if not keys or cut is None:return None
        key=card["source"];self.used_headers.add(key)
        known=self.past.setdefault(key,{})
        name=card["name"];match=self.names==name
        xy=[];xyz=[];shapes=[];ga=[];ng=[];locations=[]
        for p in keys:
            current=cache[p]
            k=(room,date,p)
            if k not in self.observed:self.observed[k]=self.matrix(current,self.gallery)[2]
            g=self.observed[k];ga.append(self.minimum(g,match));ng.append(self.minimum(g,~match))
            xy.append(current["center"]);xyz.append(current["hist"]);shapes.append(current["shape"])
            locations.extend((p,i) for i in range(len(current["center"])))
        x=np.concatenate(xyz); ct=np.concatenate(xy)
        shape=np.minimum(np.abs(np.log((np.concatenate(shapes)+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        gal,neg=np.concatenate(ga),np.concatenate(ng)
        low,high=block_dot_bounds(x,card["moments"])
        for g,v in known.items():low[g]=high[g]=x[:,BLOCKS[g]]@v
        spent=[]
        while True:
            self.counts["bound_steps"]+=1
            lo=scores(high.sum(axis=0),shape,gal,neg);hi=scores(low.sum(axis=0),shape,gal,neg)
            if len(known)==4:
                old=np.concatenate([known[i] for i in range(4)])
                ss=scores(x@old,shape,gal,neg)
                j,_,confidence=self.choose(ss,ct);idx=j if confidence<=cut else -1
                break
            idx=definite(lo,hi,ct,cut)
            if self.mode!="full" and idx is not None:
                self.counts["certified_while_partial"]+=1
                break
            if self.mode=="conservative":
                idx=-1;break
            if self.mode=="midpoint":
                j,_,confidence=self.choose(.5*(lo+hi),ct)
                idx=j if confidence<=cut else -1;break
            missing=[g for g in range(4) if g not in known]
            if self.mode=="adaptive":
                pick=max(missing,key=lambda g:(float(np.mean(high[g]-low[g]))/(BLOCKS[g].stop-BLOCKS[g].start),-g))
            else:pick=missing[0]
            vec=self.store.grant(key,pick);known[pick]=vec;spent.append(pick)
            low[pick]=high[pick]=x[:,BLOCKS[pick]]@vec
        self.queries.append(dict(source=key,new_groups=spent,known=len(known),decision=int(idx)))
        if idx<0:return None
        p,j=locations[idx];current=cache[p]
        selected=dict(plane=p,local=j,xy=ct[idx].tolist(),score=None,confidence=None)
        new=dict(name=name,plane=p,xy=selected["xy"],s=current["shape"][j].tolist(),h=current["hist"][j])
        return selected,self.header(f"{room}/{date}/{p}/{j}",new)
