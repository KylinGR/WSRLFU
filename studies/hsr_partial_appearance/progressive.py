"""Acquire nested bit planes of a past appearance only when today's report depends on them."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from quantized import pack,unpack,wire
from partial import definite,scores
from run import NativeBroker,population,instance,public_decision,minimum,matrix,choose

class Archive:
    def __init__(self,stages):
        self.stages=stages
        self.chunks={};self.receipts={};self.cost=Counter()
    def register(self,key,hist):
        z=np.asarray(hist);q=np.rint(z*255).astype("u1")
        prior=0;parts=[]
        for stage in self.stages:
            n=stage-prior
            parts.append(pack((q>>(8-stage))% (2**n),n))
            prior=stage
        self.chunks[key]=parts+[np.asarray(np.linalg.norm(z-q/255.),dtype="<f8").tobytes(),z.copy()]
    def query(self,key,index):
        value=self.chunks[key][index]
        self.cost["distinct_chunk_requests"]+=1
        if index<len(self.stages):
            self.cost["bit_bytes"]+=len(value)
            self.cost[f"fetch_{self.stages[index]}_bits"]+=1
        elif index==len(self.stages):
            self.cost["residual_bytes"]+=len(value);self.cost["fetch_radius"]+=1
        else:self.cost["exact_bytes"]+=wire(value);self.cost["fetch_exact"]+=1
        return value

class Reader:
    def __init__(self,classic,stages,archive):
        self.classic=classic;self.stages=stages;self.archive=archive
        self.saved={};self.cost=Counter();self.galleries={}
    def header(self,key,c):
        self.archive.register(key,c["h"])
        return {**{i:c[i] for i in ("name","plane","s","xy")},"id":key}
    def pick(self,cache,room,date,card,cut):
        keys=[p for p in sorted(cache) if len(cache[p]["center"])]
        if not keys or cut is None:return None
        arrays=[cache[p] for p in keys]
        v,xy,shape=[np.concatenate([f[n] for f in arrays]) for n in ("hist","center","shape")]
        idx=[(p,j) for p in keys for j in range(len(cache[p]["center"]))]
        for p in keys:
            gk=(room,date,p)
            if gk not in self.galleries:self.galleries[gk]=matrix(cache[p],self.classic.gallery)[2]
        scores_gallery=np.concatenate([self.galleries[(room,date,p)] for p in keys])
        mat=self.classic.names==card["name"]
        pos,neg=minimum(scores_gallery,mat),minimum(scores_gallery,~mat)
        shape=np.minimum(np.abs(np.log((shape+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        key=card["id"];state=self.saved.setdefault(key,dict(index=0,q=np.zeros(77,dtype=int)))
        while True:
            depth=state["index"]
            if "exact" in state:
                raw=scores(v@state["exact"],shape,pos,neg);j,_,cf=choose(raw,xy);decision=j if cf<=cut else -1
            else:
                bits=self.stages[min(depth,len(self.stages))-1] if depth else 0
                factor=2**(8-bits);q=state["q"]
                floor=np.maximum(0,(q*factor-.5)/255.)
                ceil=np.minimum(1,((q+1)*factor-.5)/255.)
                lo=v@floor;hi=v@ceil
                if "radius" in state and np.any(q):
                    center=q/255.;size=np.linalg.norm(center)
                    c=np.clip((1+size**2-state["radius"]**2)/(2*size),-1,1);u=np.clip(v@center/size,-1,1)
                    w=np.sqrt(np.maximum(0,(1-c*c)*(1-u*u)))
                    lo=np.maximum(lo,c*u-w);hi=np.minimum(hi,c*u+w)
                decision=definite(scores(np.minimum(1,hi+1e-8),shape,pos,neg),
                                  scores(np.maximum(0,lo-1e-8),shape,pos,neg),xy,cut)
            if decision is not None:break
            received=self.archive.query(key,depth)
            if depth<len(self.stages):
                extra=self.stages[depth]-bits
                state["q"]=q*2**extra+unpack(received,extra)
            elif depth==len(self.stages):
                state["radius"]=np.frombuffer(received,dtype="<f8")[0]
            else:state["exact"]=received
            state["index"]+=1
        self.cost[f"decisions_at_level_{depth}"]+=1
        if decision<0:return None
        p,j=idx[decision];f=cache[p]
        pick=dict(plane=p,local=j,xy=xy[decision].tolist(),score=None,confidence=None)
        c=dict(name=card["name"],plane=p,xy=pick["xy"],s=f["shape"][j],h=f["hist"][j])
        return pick,self.header(f"{room}/{date}/{p}/{j}",c)

def run(a):
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    broker=NativeBroker(a.work,a.geometry);rows={};totals=defaultdict(Counter)
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        for quantile in ("0.8","0.9"):
            for tag,stages in [("ladder",[1,2,4,8]),("twostep",[4,8])]:
                store=Archive(stages);reader=Reader(classic,stages,store)
                seed=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                ep=instance(room,old,seed,route,broker.day,reader,cuts[quantile],"scope")
                assert public_decision(ep)==public_decision(refs[f"{quantile}|scope|{room}|{old}"])
                c=store.cost+reader.cost
                c["bytes"]=sum(c[z] for z in ("bit_bytes","residual_bytes","exact_bytes"))
                c["consulted"]=len(reader.saved)
                c["templates_zero_bits"]=sum(s["index"]==0 for s in reader.saved.values())
                rows[f"{quantile}/{tag}/{room}/{old}"]=c;totals[f"{quantile}/{tag}"].update(c)
    a.out.write_text(json.dumps(dict(arms=totals,windows=rows),sort_keys=True,indent=2)+"\n")
    print(dict(totals))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","prior","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
