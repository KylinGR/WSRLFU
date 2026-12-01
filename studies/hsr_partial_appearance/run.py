"""Native, acquisition-limited replay with full, lazy, and no-read historical features."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hsr_closed_loop_reader"))
from broker import NativeBroker,load
from replay import instance,population
from rank import choose,minimum,matrix
from partial import GroupStore,MemoryReader,BLOCKS


def public_decision(ep):
    dates=[]
    for d in ep["dates"]:
        states={}
        for n,r in d["rows"].items():
            v={k:x for k,x in r.items() if k!="pick"}
            pick=r["pick"]
            v["pick"]=None if pick is None else [pick["plane"],pick["local"],pick["xy"]]
            states[n]=v
        dates.append(dict(visit=d["visit"],lag=d["lag"],opened=d["opened"],rounds=d["rounds"],rows=states))
    return dates


def compare(a,b):
    c=Counter()
    for x,y in zip(a,b):
        c["different_surface_sets"]+=x["opened"]!=y["opened"]
        for n,r in x["rows"].items():
            s=y["rows"][n];c["target_dates"]+=1
            c["different_first_request"]+=r["asked"][:1]!=s["asked"][:1]
            c["different_report"]+=r["pick"]!=s["pick"]
            c["different_asked"]+=r["asked"]!=s["asked"]
    return c


def acquire(args):
    refs=json.loads(gzip.decompress(args.prior.read_bytes()))["runs"]
    broker=NativeBroker(args.work,args.geometry)
    roles=("scope","fresh","one");modes=("full","static","adaptive","midpoint","conservative")
    all_stats={};rows={};logs=[]
    for room,old,cards,route,classic,cuts in population(args.visual,args.work):
        for q in ("0.8","0.9"):
            for role in roles:
                ref=public_decision(refs[f"{q}|{role}|{room}|{old}"])
                for mode in modes:
                    store=GroupStore();reader=MemoryReader(classic.gallery,store,mode,(matrix,choose,minimum))
                    inputs=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                    raw=instance(room,old,inputs,route,broker.day,reader,cuts[q],role);proj=public_decision(raw)
                    diff=compare(ref,proj)
                    if mode in ("full","static","adaptive"):
                        assert ref==proj,(room,old,q,role,mode,diff)
                    paid=sum(sum(BLOCKS[g].stop-BLOCKS[g].start for g in groups) for groups in reader.past.values())
                    group_count=sum(len(n) for n in reader.past.values());used=len(reader.used_headers)
                    stored=len(set(reader.sealed));size=paid+(8*used if mode!="full" else 0)
                    c=Counter(dict(episodes=1,decision_calls=len(reader.queries),used_template_ids=used,
                                   appearance_scalars_requested=paid,summary_scalars_requested=8*used if mode!="full" else 0,
                                   scalar_bytes_requested=8*size,fine_block_reads=group_count,
                                   any_source_registered=stored,locked_archive_bytes=8*stored*(77+(8 if mode!="full" else 0)),
                                   calls_ending_partial=sum(t["known"]<4 for t in reader.queries),
                                   calls_no_detail=sum(t["known"]==0 for t in reader.queries),
                                   untouched_templates=sum(len(x)==0 for x in reader.past.values()),
                                   fully_acquired_templates=sum(len(x)==4 for x in reader.past.values()),
                                   native_surface_grants=sum(len(t["opened"]) for t in raw["dates"])))
                    c.update(diff);c.update(reader.counts)
                    tag=f"{q}/{role}/{mode}";all_stats.setdefault(tag,Counter()).update(c)
                    rows.setdefault(tag,[]).append(dict(room=room,anchor=old,stats=c))
                    logs.append(dict(tag=tag,room=room,old=old,requests=reader.queries,decision_sha=hashlib.sha256(json.dumps(proj,sort_keys=True).encode()).hexdigest()))
        print(room,old,flush=True)
    data=gzip.compress(json.dumps(logs,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    args.trace.write_bytes(data)
    out=dict(conditions=all_stats,windows=rows,queries_sha256=hashlib.sha256(data).hexdigest(),recorded_source_opens=broker.read_count)
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for k,v in sorted(all_stats.items()):
        if k.startswith("0.8/scope"):print(k,{i:v[i] for i in ("used_template_ids","scalar_bytes_requested","calls_no_detail","different_report","different_first_request","native_surface_grants")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","visual","geometry","prior","trace","out"):p.add_argument(name,type=Path)
    a=p.parse_args();acquire(a)
