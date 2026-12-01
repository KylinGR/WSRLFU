"""Budgeted irreversible deletion with same-history checking of every signed location."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

from run import NativeBroker,population,instance,choose,minimum,matrix,public_decision,compare
from replay import Visual
from score import Scorer
from partial import MemoryReader,BLOCKS


class CompressedTemplates:
    def __init__(self,budget):
        self.budget=budget
        self.rows={}
        self.num_scalars={}

    def register(self,key,value):
        parts=[np.asarray(value[s],float) for s in BLOCKS]
        moments=[(float(v.sum()),float(np.linalg.norm(v-v.mean()))) for v in parts]
        candidates=[g for g in range(4) if moments[g][1]>0]
        subsets=(c for n in range(len(candidates)+1) for c in itertools.combinations(candidates,n))
        subsets=[c for c in subsets if sum(len(parts[g]) for g in c)<=self.budget]
        def priority(subset):
            return (-sum(moments[g][1]**2 for g in subset),sum(len(parts[g]) for g in subset),subset)
        selected=min(subsets,key=priority)
        self.rows[key]={g:parts[g].copy() for g in selected}
        self.num_scalars[key]=sum(len(x) for x in self.rows[key].values())
        return moments


class BudgetReader(MemoryReader):
    def __init__(self,classic,store,rule):
        super().__init__(classic.gallery,store,rule,(matrix,choose,minimum))

    def pick(self,cache,room,date,card,cut):
        key=card["source"]
        # Accessible detail was chosen on the old date. Constant groups are exactly
        # reconstructible from their two moments; they take no fine archive space.
        known=self.store.rows[key].copy()
        for g,(s,dev) in enumerate(card["moments"]):
            if dev==0:
                block=BLOCKS[g]
                known[g]=np.full(block.stop-block.start,s/(block.stop-block.start))
        self.past[key]=known
        return super().pick(cache,room,date,card,cut)


def execute(args):
    ref=json.loads(gzip.decompress(args.prior.read_bytes()))["runs"]
    broker=NativeBroker(args.work,args.geometry)
    traces={}
    for room,old,cards,route,reader,cuts in population(args.visual,args.work):
        for q in ("0.8","0.9"):
            for budget in (0,5,24,29,48,53,77):
                for rule in ("conservative","midpoint"):
                    store=CompressedTemplates(budget)
                    model=BudgetReader(reader,store,rule)
                    hdr=[model.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                    run=instance(room,old,hdr,route,broker.day,model,cuts[q],"scope")
                    baseline=public_decision(ref[f"{q}|scope|{room}|{old}"])
                    if budget==77:assert public_decision(run)==baseline
                    cap=dict(templates=len(store.rows),fine=sum(store.num_scalars.values()),
                             storage_bytes=8*(len(store.rows)*8+sum(store.num_scalars.values())),
                             discarded_scalars=77*len(store.rows)-sum(store.num_scalars.values()))
                    tag=f"{q}/{budget}/{rule}/{room}/{old}"
                    traces[tag]=dict(run=run,cost=cap,diff=compare(baseline,public_decision(run)))
        print(room,old,len(traces),flush=True)
    args.trace.write_bytes(gzip.compress(json.dumps(traces,sort_keys=True,separators=(",",":")).encode(),mtime=0))


def evaluate(args):
    sealed=json.loads(gzip.decompress(args.trace.read_bytes()))
    evalr=Scorer(args.visual)
    stats=defaultdict(Counter); rooms=defaultdict(lambda:defaultdict(Counter))
    for tag,record in sealed.items():
        q,b,rule,room,old=tag.split("/");key="/".join((q,b,rule))
        counts=Counter(record["cost"]);counts.update(record["diff"])
        for d in record["run"]["dates"][1:]:
            counts["followup_surfaces"]+=len(d["opened"])
            for name,r in d["rows"].items():
                label,_=evalr.adjudicate(room,d["visit"],name,r)
                counts[label]+=1;counts["followup_jobs"]+=1
        stats[key].update(counts);rooms[room][key].update(counts)
    assert len(sealed)==308 and all(v["followup_jobs"]==176 for v in stats.values())
    out=dict(arms=stats,by_room=rooms,trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for k,v in sorted(stats.items()):
        if k.startswith("0.8/"):print(k,*[v[z] for z in ("storage_bytes","correct","different_name","unsupported","followup_surfaces","different_report")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);c=p.add_subparsers(required=True)
    e=c.add_parser("acquire");e.set_defaults(action=execute)
    for n in ("work","visual","geometry","prior","trace"):e.add_argument(n,type=Path)
    e=c.add_parser("score");e.set_defaults(action=evaluate)
    for n in ("visual","trace","out"):e.add_argument(n,type=Path)
    args=p.parse_args();args.action(args)
