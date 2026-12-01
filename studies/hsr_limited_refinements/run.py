"""Spend a bounded number of historical appearance lookups during native HSR replay."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sys
import math
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"hsr_partial_appearance"))
from quantized import Reader as Coarse
from run import population,instance,NativeBroker,public_decision,compare
from score import Scorer

class Archive:
    def __init__(self):
        self.rows={}
    def write(self,key,c):
        self.rows[key]=dict(c,h=np.asarray(c["h"]).copy())
    def exact(self,key):
        return self.rows[key]

class Agent:
    def __init__(self,full,store,budget,policy):
        self.full=full;self.store=store;self.left=budget;self.policy=policy
        self.bounded=Coarse(full.gallery,4,"permanent")
        self.center=Coarse(full.gallery,4,"approx")
        self.opened={};self.c=Counter()
    def header(self,key,c):
        self.store.write(key,c)
        hdr=self.bounded.header(key,c)
        self.center.header(key,c)
        return hdr
    def pick(self,cache,room,date,card,cut):
        source=card["source"]
        if source in self.opened:
            output=self.full.pick(cache,room,date,self.opened[source],cut)
        else:
            prev=self.bounded.count["ambiguous_open"]
            output=self.bounded.pick(cache,room,date,card,cut)
            if self.bounded.count["ambiguous_open"]!=prev:
                self.c["unresolved_opportunities"]+=1
                if self.left:
                    spend=self.policy=="first"
                    if self.policy in ("positive","open"):
                        approx=self.center.pick(cache,room,date,card,cut)
                        spend=(approx is not None)==(self.policy=="positive")
                    if self.policy=="privileged":
                        # Privileged reference is scored separately in every output.
                        spend=self.full.pick(cache,room,date,self.store.exact(source),cut) is not None
                    if spend:
                        self.left-=1;self.c["paid"]+=1
                        self.opened[source]=self.store.exact(source)
                        output=self.full.pick(cache,room,date,self.opened[source],cut)
                        self.c["paid_then_signed"]+=output is not None
            elif output is not None:self.c["coarse_signature"]+=1
        if output is None:return None
        pick,_=output
        p,j=pick["plane"],pick["local"]
        f=cache[p];c=dict(name=card["name"],plane=p,xy=pick["xy"],s=f["shape"][j].tolist(),h=f["hist"][j])
        return pick,self.header(f"{room}/{date}/{p}/{j}",c)

def run(a):
    sources=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    coarse=json.loads(gzip.decompress(a.coarse.read_bytes()))
    broker=NativeBroker(a.work,a.geometry);scorer=Scorer(a.visual)
    summary=defaultdict(Counter);windows={}
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        for q in ("0.8","0.9"):
            full=public_decision(sources[f"{q}|scope|{room}|{old}"])
            for frac in (0,.25,.5,1,2,"unlimited"):
                for policy in (("first",) if frac=="unlimited" else ("first","positive","open","privileged")):
                    budget=10000 if frac=="unlimited" else math.ceil(frac*len(cards))
                    reader=Agent(classic,Archive(),budget,policy)
                    inputs=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                    ep=instance(room,old,inputs,route,broker.day,reader,cuts[q],"scope")
                    proj=public_decision(ep)
                    if frac==0:assert proj==public_decision(coarse[f"{q}/4/permanent/{room}/{old}"]["run"])
                    if frac=="unlimited":assert proj==full
                    c=reader.c.copy();c.update(compare(full,proj))
                    c["at_most_tokens"]+=budget;c["used_sources"]+=len(reader.opened)
                    for d in ep["dates"][1:]:
                        c["purchased_surfaces"]+=len(d["opened"])
                        for name,r in d["rows"].items():
                            c[scorer.adjudicate(room,d["visit"],name,r)[0]]+=1
                    k=f"{q}/{frac}/{policy}";windows[f"{k}/{room}/{old}"]=c;summary[k].update(c)
        print(room,old,flush=True)
    a.out.write_text(json.dumps(dict(arms=summary,windows=windows),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","prior","coarse","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
