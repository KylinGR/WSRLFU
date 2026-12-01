"""Permanently coarsen old cards and audit all refined certificates on the actor's own history."""
import argparse
from collections import Counter,defaultdict
import gzip,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"hsr_partial_appearance"))
from run import NativeBroker,population,instance,public_decision,compare,minimum
from quantized import Reader,unpack
from partial import scores,definite
from score import Scorer
from tight import bounds

class Actor(Reader):
    def __init__(self,classic,bits):
        super().__init__(classic.gallery,bits,"permanent")
        self.extra=Counter()
    def pick(self,cache,room,date,card,cut):
        previous=self.count["ambiguous_open"]
        result=super().pick(cache,room,date,card,cut)
        if self.count["ambiguous_open"]==previous:return result
        ps=[p for p in sorted(cache) if len(cache[p]["center"])]
        v,xy,sh=[np.concatenate([cache[p][n] for p in ps]) for n in ("hist","center","shape")]
        gallery=np.concatenate([self.cache[(room,date,p)] for p in ps])
        m=self.names==card["name"];pos,neg=minimum(gallery,m),minimum(gallery,~m)
        sh=np.minimum(np.abs(np.log((sh+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        q=unpack(card["payload"],self.bits)/self.levels
        lo,hi=bounds(v,q,card["radius"],self.levels)
        self.extra["tight_queries"]+=1
        self.extra["candidate_bounds"]+=len(v)
        j=definite(scores(hi,sh,pos,neg),scores(lo,sh,pos,neg),xy,cut)
        if j is None:
            self.extra["inconclusive"]+=1;return None
        self.extra["additional_certificates"]+=1
        if j<0:return None
        self.extra["additional_signatures"]+=1
        p,i=[(p,i) for p in ps for i in range(len(cache[p]["center"]))][j]
        f=cache[p];pick=dict(plane=p,local=i,xy=xy[j].tolist(),score=None,confidence=None)
        nc=dict(name=card["name"],plane=p,xy=pick["xy"],s=f["shape"][i].tolist(),h=f["hist"][i])
        return pick,self.header(f"{room}/{date}/{p}/{i}",nc)

class Auditor:
    def __init__(self,actor,reference):
        self.actor=actor;self.reference=reference;self.held={};self.c=Counter()
    def header(self,k,c):
        self.held[k]=c
        return self.actor.header(k,c)
    def pick(self,cache,room,date,card,cut):
        result=self.actor.pick(cache,room,date,card,cut)
        old=self.held[card["source"]];truth=self.reference.pick(cache,room,date,old,cut)
        identify=lambda p:None if p is None else (p[0]["plane"],p[0]["local"])
        if result:
            assert identify(result)==identify(truth)
            self.c["same_history_signed"]+=1
            item,new=result;f=cache[item["plane"]]
            self.held[new["source"]]=dict(name=card["name"],plane=item["plane"],xy=item["xy"],s=f["shape"][item["local"]],h=f["hist"][item["local"]])
        self.c["same_history_open_in_place_of_name"]+=(result is None and truth is not None)
        return result

def run(a):
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    b=NativeBroker(a.work,a.geometry);scorer=Scorer(a.visual);data=defaultdict(Counter);windows={}
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        for threshold in ("0.8","0.9"):
            for bits in (4,8):
                act=Actor(classic,bits);audit=Auditor(act,classic)
                seed=[audit.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                ep=instance(room,old,seed,route,b.day,audit,cuts[threshold],"scope")
                assert not act.full_archive and not act.fetched
                c=act.extra+audit.c;c.update(compare(public_decision(refs[f"{threshold}|scope|{room}|{old}"]),public_decision(ep)))
                c['total_store_bytes']=sum(act.registered.values())
                for d in ep["dates"][1:]:
                    c["surfaces"]+=len(d["opened"])
                    for n,r in d["rows"].items():c[scorer.adjudicate(room,d["visit"],n,r)[0]]+=1
                k=f"{threshold}/{bits}";windows[f"{k}/{room}/{old}"]=c;data[k].update(c)
        print(room,old,flush=True)
    a.out.write_text(json.dumps(dict(arms=data,windows=windows),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","prior","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
