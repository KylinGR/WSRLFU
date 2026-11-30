"""Recheck every archived witness, lower bound, exact small answer and recorded timing."""
import argparse
from collections import Counter,defaultdict
from math import inf
from pathlib import Path
import json
import statistics
from time import perf_counter
from benchmark import setup
from solver import Task
from verify import input_rec,verify

def median(a):
    return float(statistics.median(a)) if a else None

def read_once_value(p):
    # Post-test structural control: ignore documentary groups (a relaxation). No background or shared atom.
    if p["domain"]:return None
    rec=set(input_rec(p).values());nodes=set()
    def walk(e):
        op,*args=e
        if op=="v":
            x=args[0]
            if x in nodes:raise ValueError("shared")
            nodes.add(x)
            return (1 if -x in rec else inf,1 if x in rec else inf)
        if op=="not":return walk(args[0])[::-1]
        k=args.pop(0) if op=="k" else (len(args) if op=="and" else 1)
        children=[walk(c) for c in args]
        n=len(children)
        return tuple(sum(sorted(row[v] for row in children)[:needed]) if needed>0 and needed<=n else (0 if needed<=0 else inf)
                     for v,needed in enumerate((n-k+1,k)))
    try:
        size=walk(p["expr"])[p["wanted"]]
        return None if size==inf else size
    except ValueError:return None


def summarize(inputs,raw):
    mapping,appearance=setup(inputs);rows=[json.loads(l) for l in raw.read_text().splitlines()]
    by={(r["instance"],r["method"]):r for r in rows};assert len(rows)==len(by)
    cross=Counter();checks={};preflight={}
    for uid,p in mapping.items():
        before=perf_counter();job=Task(p);tag=job.status();job.opp.delete();preflight[uid]=(perf_counter()-before)*1000
        results=[r for (key,_),r in by.items() if key==uid]
        expected_methods={"ihs","optux","delete","bdd"}
        if p["n"]<=10 and len(p["receipts"])<=12:expected_methods.add("brute")
        assert {r["method"] for r in results}==expected_methods
        for r in results:
            assert verify(p,r) and r["verified"] and r["reason"] in ("complete","wall_cap","memory_cap")
            cross["verified_method_outputs"]+=1
            if tag=="ready":assert r["proof"] is not None
            else:assert r["status"]==tag
        if tag!="ready":continue
        exacts={len(r["proof"]) for r in results if r["status"]=="optimal"}
        assert len(exacts)<=1
        ihs=by[uid,"ihs"]
        if ihs["status"]=="optimal":assert len(ihs["proof"])==ihs["lower"]
        if "brute" in expected_methods:
            br=by[uid,"brute"];assert br["status"]=="optimal"
            cross["small_exact_ready"]+=1
            for r in results:assert len(r["proof"])>=len(br["proof"])
        structural=read_once_value(p)
        if structural is not None:
            assert all(len(r["proof"])>=structural for r in results)
        best=min(len(r["proof"]) for r in results)
        lower=max(ihs["lower"],structural if structural is not None else 0,
                  len(by[uid,"brute"]["proof"]) if "brute" in expected_methods else 0)
        assert lower<=best
        if lower==best:
            cross["independently_exact_across_methods"]+=1
            if exacts:assert next(iter(exacts))==best
        checks[uid]=dict(offline_independent_lower=lower,best_upper=best,ihs_online_bounds=[ihs["lower"],len(ihs["proof"])],
                         read_once_relaxed_lower=structural)
    def table(s):
        d={}
        for m in ("ihs","optux","bdd","delete","brute"):
            rr=[by[x,m] for x in s if (x,m) in by]
            ready=[r for r in rr if r["proof"] is not None]
            if not rr:continue
            d[m]=dict(attempts=len(rr),ready=len(ready),states=dict(Counter(r["status"] for r in rr)),
                      stop=dict(Counter(r["reason"] for r in rr)),
                      ready_stop=dict(Counter(r["reason"] for r in ready)),
                      verified_optimum_outputs=sum(len(r["proof"])==checks[r["instance"]]["offline_independent_lower"] for r in ready),
                      median_total_ms=median([r["seconds"]*1000 for r in rr]),
                      median_ready_ms=median([r["seconds"]*1000 for r in ready]),
                      median_check_ms=median([r["check_seconds"]*1000 for r in rr]),
                      ready_proof_sizes=dict(Counter(len(r["proof"]) for r in ready)),
                      ready_lower_bounds=dict(Counter(r["lower"] for r in ready)))
        return d
    grouped={}
    for c in appearance:
        groups=[c["source"]]
        if c["source"]=="topology":
            groups+=["/".join([c["source"],str(c["k"]),c["menu"],"stress" if c["stress"] else "clear"])]
        for g in groups:grouped.setdefault(g,[]).append(c["instance"])
    return dict(unique_inputs=len(mapping),occurrences=len(appearance),isolated_solver_runs=len(by),
                controls=dict(cross),unique=table(list(mapping)),occurrence_weighted=table([a["instance"] for a in appearance]),
                stratified={k:{"unique":len(set(v)),"occurrences":len(v),"methods":table(v)} for k,v in grouped.items()},
                postcheck=checks,preflight_ms_note="Separate single-process retiming of CNF compilation and shared admissibility check on all unique cases. Online measured wall time includes this step.",
                observed_preflight_median_ms=median(list(preflight.values())),original_native_physical_service={
                    str(k):v for k,v in Counter((a["physical_service"],a["branch"]) for a in appearance if a["source"]=="native").items()})
if __name__=="__main__":
    r=argparse.ArgumentParser();r.add_argument("input",type=Path);r.add_argument("raw",type=Path);r.add_argument("output",type=Path)
    a=r.parse_args();res=summarize(a.input,a.raw)
    with a.output.open("x") as f:json.dump(res,f,sort_keys=True,indent=2);f.write("\n")
    print(res["controls"]);print("unique",res["unique_inputs"],"occurrences",res["occurrences"])
