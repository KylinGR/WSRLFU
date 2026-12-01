"""Exhibit compatible old appearances that require distinct decisions at a real patrol history."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from partial import BLOCKS, block_dot_bounds, definite, scores
from run import NativeBroker,population,instance,public_decision,matrix,minimum,choose

def permitted(z,bits):
    if bits==0:
        groups=[np.arange(77)[g] for g in BLOCKS]
        return groups,np.array([(z[g].sum(),np.linalg.norm(z[g]-z[g].mean())) for g in groups]).ravel()
    levels=(1<<bits)-1
    bins=np.rint(z*levels)
    return [np.flatnonzero(bins==v) for v in np.unique(bins)],np.r_[bins,np.linalg.norm(z-bins/levels)]

def bounds(z,x,bits):
    if not bits:
        step=permitted(z,0)[1].reshape(4,2)
        low,high=block_dot_bounds(x,step)
        return low.sum(axis=0),high.sum(axis=0)
    levels=(1<<bits)-1
    q=np.rint(z*levels)/levels
    lo=x@np.maximum(0,q-.5/levels)
    hi=x@np.minimum(1,q+.5/levels)
    n=np.linalg.norm(q)
    if n:
        c=np.clip((1+n*n-np.sum((z-q)**2))/(2*n),-1,1)
        u=np.clip(x@q/n,-1,1)
        w=np.sqrt(np.maximum(0,(1-c*c)*(1-u*u)))
        lo=np.maximum(lo,c*u-w);hi=np.minimum(hi,c*u+w)
    return np.maximum(0,lo-1e-8),np.minimum(1,hi+1e-8)

def outcomes(distances,xy,cut):
    winners=np.argmin(distances,axis=0)
    columns=np.arange(len(winners))
    best=distances[winners,columns]
    far=np.linalg.norm(xy[:,None,:]-xy[winners][None,:,:],axis=-1)>=.10
    nearest=np.min(np.where(far,distances,np.inf),axis=0)
    return np.where(best+.20*np.maximum(0,.15-(nearest-best))<=cut,winners,-1)

def find_witness(z,x,groups,base,metadata,cut):
    alternatives=np.broadcast_to(z,(2*len(x),len(z))).copy()
    for g in groups:
        order=np.argsort(x[:,g],axis=1,kind="stable")
        ix=g[order]
        sorted_old=np.sort(z[g])
        for offset,values in ((0,sorted_old),(len(x),sorted_old[::-1])):
            alternatives[np.arange(offset,offset+len(x))[:,None],ix]=values
    shape,pos,neg,xy=metadata
    dots=x@alternatives.T
    ds=scores(dots,shape[:,None],pos[:,None],neg[:,None])
    choices=outcomes(ds,xy,cut)
    changed=np.flatnonzero(choices!=base)
    if len(changed):
        i=int(changed[0]);return alternatives[i],int(choices[i]),i%len(x),i<len(x)
    return None

class Audit:
    def __init__(self,original):
        self.original=original;self.rows=[]
    def pick(self,cache,room,date,card,cut):
        actual=self.original.pick(cache,room,date,card,cut)
        keys=[p for p in sorted(cache) if len(cache[p]["center"])]
        if not keys or cut is None:return actual
        features=[cache[p] for p in keys]
        x,xy,shape=[np.concatenate([f[name] for f in features]) for name in ("hist","center","shape")]
        labels=[(p,i) for p in keys for i in range(len(cache[p]["center"]))]
        z=np.asarray(card["h"]);match=self.original.names==card["name"]
        mat=np.concatenate([self.original.by_cloud[(room,date,p)] for p in keys])
        pos,neg=minimum(mat,match),minimum(mat,~match)
        shape=np.minimum(np.abs(np.log((shape+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        base=-1 if actual is None else labels.index((actual[0]["plane"],actual[0]["local"]))
        assert base==outcomes(scores(x@z,shape,pos,neg)[:,None],xy,cut)[0]
        for bits in (0,1,2,4,8):
            tag="blocks" if bits==0 else str(bits)
            lo,hi=bounds(z,x,bits);cert=definite(scores(hi,shape,pos,neg),scores(lo,shape,pos,neg),xy,cut)
            row=dict(kind=tag,room=room,visit=date,name=card["name"],full=base,status="unresolved")
            if cert is not None:
                assert cert==base;row["status"]="unique"
            else:
                groups,header=permitted(z,bits)
                changed=find_witness(z,x,groups,base,(shape,pos,neg,xy),cut)
                if changed:
                    alt,index,driver,increasing=changed
                    assert np.allclose(permitted(alt,bits)[1],header,rtol=0,atol=1e-12)
                    check=self.original.pick(cache,room,date,dict(card,h=alt.tolist()),cut)
                    alt_index=-1 if check is None else labels.index((check[0]["plane"],check[0]["local"]))
                    assert alt_index==index and index!=base
                    row.update(status="ambiguous",alternative=index,driver=driver,ascending=bool(increasing))
            self.rows.append(row)
        return actual

def run(a):
    broker=NativeBroker(a.work,a.geometry);rows=[]
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        reader=Audit(classic)
        ep=instance(room,old,cards,route,broker.day,reader,cuts["0.8"],"scope")
        assert public_decision(ep)==public_decision(refs[f"0.8|scope|{room}|{old}"])
        rows.extend(dict(anchor=old,**r) for r in reader.rows)
    total={}
    for r in rows:total.setdefault(r["kind"],Counter()).update([r["status"]])
    a.out.write_text(json.dumps(dict(counts=total,rows=rows),sort_keys=True,indent=2)+"\n")
    print(total)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","prior","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
