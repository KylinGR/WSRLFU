"""Price the cell, residual shell, and their intersection against the same exact decisions."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import zlib
import numpy as np
from partial import definite,scores
from quantized import wire,pack
from run import NativeBroker,population,instance,public_decision,minimum,choose

class Audit:
    def __init__(self,classic):
        self.classic=classic
        self.seen=defaultdict(set);self.fine=defaultdict(set);self.counts=defaultdict(Counter)
    def pick(self,cache,room,date,card,cut):
        pick=self.classic.pick(cache,room,date,card,cut)
        keys=[p for p in sorted(cache) if len(cache[p]["center"])]
        if not keys or cut is None:return pick
        z=np.asarray(card["h"])
        source=card["id"]
        v,xy,sh=[np.concatenate([cache[p][n] for p in keys]) for n in ("hist","center","shape")]
        loc=[(p,j) for p in keys for j in range(len(cache[p]["center"]))]
        m=self.classic.names==card["name"]
        gallery=np.concatenate([self.classic.by_cloud[(room,date,p)] for p in keys])
        pos,neg=minimum(gallery,m),minimum(gallery,~m)
        sh=np.minimum(np.abs(np.log((sh+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        full=-1 if pick is None else loc.index((pick[0]["plane"],pick[0]["local"]))
        for bits in (1,2,4,8):
            levels=(1<<bits)-1;bins=np.rint(z*levels).astype("u1");q=bins/levels
            radius=np.linalg.norm(z-q);size=np.linalg.norm(q)
            cell_lo=v@np.maximum(0,q-.5/levels);cell_hi=v@np.minimum(1,q+.5/levels)
            if size:
                c=np.clip((1+size*size-radius*radius)/(2*size),-1,1);u=np.clip(v@q/size,-1,1)
                spread=np.sqrt(np.maximum(0,(1-c*c)*(1-u*u)))
                shell_lo=c*u-spread;shell_hi=c*u+spread
            else:shell_lo=np.zeros(len(v));shell_hi=np.ones(len(v))
            for method,lo,hi in (("box",cell_lo,cell_hi),("shell",shell_lo,shell_hi),
                                 ("both",np.maximum(cell_lo,shell_lo),np.minimum(cell_hi,shell_hi))):
                k=f"{bits}/{method}";stat=self.counts[k]
                if source not in self.seen[k]:
                    raw=pack(bins,bits)+(b"" if method=="box" else np.asarray(radius,dtype="<f8").tobytes())
                    stat["header"]+=len(raw);stat["compressed_header"]+=1+min(len(raw),len(zlib.compress(raw,6)))
                    self.seen[k].add(source)
                if source not in self.fine[k]:
                    result=definite(scores(np.minimum(1,hi+1e-8),sh,pos,neg),scores(np.maximum(0,lo-1e-8),sh,pos,neg),xy,cut)
                    if result is not None:
                        assert result==full;stat["certified"]+=1
                    else:
                        self.fine[k].add(source);stat["fine_bytes"]+=wire(z);stat["refetches"]+=1
                if source in self.fine[k]:
                    j,_,cf=choose(scores(v@z,sh,pos,neg),xy)
                    assert (j if cf<=cut else -1)==full
                stat["decisions_checked"]+=1
        if pick is None:return None
        item,new=pick
        return item,dict(new,id=f"{room}/{date}/{item['plane']}/{item['local']}")
def run(a):
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    broker=NativeBroker(a.work,a.geometry);rows={};totals=defaultdict(Counter)
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        for q in ("0.8","0.9"):
            reader=Audit(classic)
            seed=[dict(c,id=f"old/{room}/{old}/{c['name']}") for c in cards]
            ep=instance(room,old,seed,route,broker.day,reader,cuts[q],"scope")
            assert public_decision(ep)==public_decision(refs[f"{q}|scope|{room}|{old}"])
            for k,s in reader.counts.items():
                s["bytes"]=s["header"]+s["fine_bytes"];s["compressed_bytes"]=s["compressed_header"]+s["fine_bytes"]
                rows[f"{q}/{k}/{room}/{old}"]=s;totals[f"{q}/{k}"].update(s)
    a.out.write_text(json.dumps(dict(arms=totals,windows=rows),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","prior","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
