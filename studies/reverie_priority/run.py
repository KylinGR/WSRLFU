"""Causal origin purchase and priority resolution on released indoor elevation-band graphs."""
import argparse
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from geometry import P,catalog
from corpus import split_ids

SOURCE=P.parent/"reverie_survey"
Q=.25
PRICES=(0.,.5,1.,2.,5.,10.,20.)
VARIANTS={"primary":(.15,1.8),"narrow":(.10,2.),"wide":(.20,1.6)}
ALPHA={0:"low",1:"middle",2:"high",3:"none"}


def official_test(zipfile):
    with ZipFile(zipfile) as z:
        fn=next(f for f in z.namelist() if f.endswith("/tasks/REVERIE/data/REVERIE_test.json"))
        return sorted({row["scan"] for row in json.loads(z.read(fn))})


def resolve(history,order):
    possible=set()
    for state in product(*[([0,1] if v is None else [v]) for v in history]):
        possible.add(next((ALPHA[v] for v in order if state[v]),"none"))
    return possible.pop() if len(possible)==1 else None


def simulate(building,nodes,reverse,highest,early):
    oi=2 if reverse else 0; di=2-oi
    tour=[oi,1,di];order=(2,1,0) if highest else (0,1,2)
    readings=[None]*3;looks=[];witness={}
    def acquire(index):
        vp=building.ids[nodes[index]]; inventory=building.publish.at(vp)
        readings[index]=None if inventory is None else int("chair" in inventory)
        looks.append(index)
        if readings[index]==1:witness[index]=inventory["chair"][0]
    if early:acquire(oi)
    for site in tour[1:]:acquire(site)
    answer=resolve(readings,order)
    needs=not early and answer is None
    if needs:
        acquire(oi)
        answer=resolve(readings,order)
    if answer in ("low","middle","high"):
        marked=next(k for k,v in ALPHA.items() if v==answer)
        assert marked in witness and witness[marked]==building.ids[nodes[marked]]
    return dict(revisit=needs,optional_meters=2*float(building.dist[nodes[oi],nodes[di]]) if needs else 0.,
                optional_reads=int(early or needs),answer=answer,visited=looks,bits=readings[:])


def records(root,houses,variant):
    out=[]
    for house in houses:
        graph,plateaus,jobs,z=catalog(root,house,*VARIANTS[variant])
        cases=[]
        for nodes in jobs:
            common=float(graph.dist[nodes[0],nodes[1]]+graph.dist[nodes[1],nodes[2]])
            case=dict(nodes=[graph.ids[i] for i in nodes],elevations=[float(z[i]) for i in nodes],
                common=common,origin_terminal_geodesic=float(graph.dist[nodes[0],nodes[2]]),schedules={})
            for reverse in (False,True):
                for hi in (False,True):
                    key=("down" if reverse else "up")+"_"+("highest" if hi else "lowest")
                    early=simulate(graph,nodes,reverse,hi,True)
                    lazy=simulate(graph,nodes,reverse,hi,False)
                    assert early["answer"]==lazy["answer"]
                    case["schedules"][key]=dict(early=early,defer=lazy)
            cases.append(case)
        out.append(dict(house=house,plateaus=[{"elevation":c,"support":len(g)} for c,g in plateaus],
                        jobs=len(cases),cases=cases))
    return out


def summarize(groups):
    active=[h for h in groups if h["jobs"]]
    x=dict(total_buildings=len(groups),eligible_buildings=len(active),jobs=sum(h["jobs"] for h in active),
           distinct_stations=sum(len({n for c in h["cases"] for n in c["nodes"]}) for h in active),
           fewer_than_three_bands=sum(len(h["plateaus"])<3 for h in groups),
           geometry_without_eligible_trip=sum(len(h["plateaus"])>=3 and not h["jobs"] for h in groups),
           eligible=[h["house"] for h in active],cells={},directions={})
    if not active:return x
    x["mean_common_meters"]=float(np.mean([np.mean([c["common"] for c in g["cases"]]) for g in active]))
    x["distinct_ground_span_m"]=[float(f([c["elevations"][2]-c["elevations"][0] for h in active for c in h["cases"]])) for f in (min,max)]
    rng=np.random.default_rng(12820001)
    draws=rng.integers(len(active),size=(20000,len(active)))
    charge={};returns={}
    for d in ("up","down"):
        for order in ("lowest","highest"):
            key=d+"_"+order
            matched=[[(case,case["schedules"][key]["defer"]) for case in h["cases"]] for h in active]
            pr=np.array([np.mean([r["revisit"] for _,r in rr]) for rr in matched])
            meters=np.array([np.mean([r["optional_meters"] for _,r in rr]) for rr in matched])
            p,m=float(pr.mean()),float(meters.mean());charge[key]=meters;returns[key]=pr
            x["cells"][key]=dict(returns=sum(r["revisit"] for rr in matched for _,r in rr),
                replies=Counter(str(r["answer"]) for rr in matched for _,r in rr),read_fraction_if_issued=p,
                mean_return_m_per_order=m,extra_m_per_shift=Q*m,extra_reads_per_shift=Q*p,
                threshold_lambda=Q*m/(1-Q*p),early_minus_defer_sensitivity={str(v):v*(1-Q*p)-Q*m for v in PRICES})
        first,last=(d+"_lowest",d+"_highest") if d=="up" else (d+"_highest",d+"_lowest")
        difference=charge[first]-charge[last]
        ci=np.quantile(difference[draws].mean(axis=1),[.0125,.9875]).tolist()
        shared={}
        for v in PRICES:
            costs=[(v,Q*(float(charge[k].mean())+v*float(returns[k].mean()))) for k in (first,last)]
            best_common=min(sum(q[0] for q in costs)/2,sum(q[1] for q in costs)/2)
            shared[str(v)]=best_common-sum(min(q) for q in costs)/2
        x["directions"][d]=dict(origin_first_minus_last_m=float(difference.mean()),simultaneous95=ci,
                              positive_buildings=int(np.count_nonzero(difference>1e-8)),shared_action_excess=shared)
    x["passes_support_gate"]=len(active)>=5 and all(v["simultaneous95"][0]>0 for v in x["directions"].values())
    return x


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("--zip",type=Path,required=True)
    p.add_argument("--split",choices=["train","val_unseen","test"],required=True)
    args=p.parse_args()
    lock=json.loads((P/"freeze.json").read_text())
    for path,d in lock["files"].items():assert hashlib.sha256((P/path).read_bytes()).hexdigest()==d
    assert hashlib.sha256(args.zip.read_bytes()).hexdigest()==lock["upstream_zip"]
    houses=official_test(args.zip) if args.split=="test" else split_ids(args.root,args.split)
    assert lock["cohorts"][args.split]==houses
    summary={}
    for v in VARIANTS:
        groups=records(args.root,houses,v)
        if v=="primary":(P/(args.split+"_jobs.json")).write_text(json.dumps(groups,separators=(",",":"))+"\n")
        summary[v]=summarize(groups)
    (P/(args.split+"_results.json")).write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":main()
