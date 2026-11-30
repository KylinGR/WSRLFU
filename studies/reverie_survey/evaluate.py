"""On-site annotation-only disclosures on native REVERIE indoor viewpoint graphs."""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from corpus import P,Building,mask,split_ids

ORDERS=list(itertools.permutations(range(3)))
CODES=np.arange(17)
BITS=np.array([c if c<16 else 0 for c in CODES])
SETTLED=np.asarray([s.bit_count()>=2 for s in range(16)])
POLICIES=("complete","short_stop","best_order","adaptive")


class Prior:
    def __init__(self,joint):
        self.marg=[joint.sum(axis=tuple(j for j in range(3) if j!=i)) for i in range(3)]
        self.finish={}
        for a,b in itertools.permutations(range(3),2):
            table=np.transpose(joint,(a,b,3-a-b)).sum(axis=2)
            success=SETTLED[BITS[:,None]|BITS[None,:]]
            self.finish[a,b]=(success*table).sum(axis=1)/self.marg[a]


def plan(dist,prior):
    # dist uses S, three stations, and T. Only the frozen training law and
    # the current building geometry enter the calculation.
    complete={}
    expected={};after={}
    for a,b,c in ORDERS:
        i,j,k=a+1,b+1,c+1
        to_last=dist[j,k]+dist[k,4]
        complete[a,b,c]=float(dist[0,i]+dist[i,j]+to_last)
        q=prior.finish[a,b]
        pending=dist[i,j]+q*dist[j,4]+(1-q)*to_last
        values=np.where(SETTLED[BITS],dist[i,4],pending)
        expected[a,b,c]=float(dist[0,i]+prior.marg[a]@values)
        after[a,b]=values
    raw=min(ORDERS,key=lambda order:(complete[order],order))
    fixed=min(ORDERS,key=lambda order:(expected[order],order))
    firstcost=[];second={}
    for a in range(3):
        x,y=[j for j in range(3) if j!=a]
        best=np.minimum(after[a,x],after[a,y])
        second[a]=np.where(after[a,x]<=after[a,y],x,y)
        firstcost.append(float(dist[0,a+1]+prior.marg[a]@best))
    start=int(np.argmin(firstcost))
    assert firstcost[start]<=expected[fixed]+1e-7
    return raw,fixed,start,second,dict(complete=complete[raw],best_fixed=expected[fixed],adaptive=firstcost[start])


def episode(building,job,plan_data,policy,roster,deny=None):
    raw,fixed,start,second,_=plan_data
    node=job[0];route=[node];visited=[];seen={};fields={};first_mask=None
    while len(visited)<3:
        if policy!="complete" and len(seen)>=2:break
        if policy in ("complete","short_stop"):
            a=raw[len(visited)]
        elif policy=="best_order":
            a=fixed[len(visited)]
        elif not visited:a=start
        elif len(visited)==1:a=int(second[start][first_mask])
        else:a=next(k for k in range(3) if k not in visited)
        assert a not in visited
        station=job[a+1]; route.extend(building.path(node,station)[1:]);node=station
        if deny and station in deny:raise AssertionError("unbought station was queried")
        answer=building.publish.at(building.ids[node])
        if not visited:first_mask=mask(answer,roster)
        visited.append(a);fields[a]=answer
        if answer is not None:
            for name in roster:
                if name in answer:seen.setdefault(name,answer[name])
    route.extend(building.path(node,job[-1])[1:])
    travel=sum(float(building.weights[a,b]) for a,b in zip(route,route[1:]))
    assert all(building.weights[a,b]>0 for a,b in zip(route,route[1:]))
    observed=set(route)
    assert all(job[a+1] not in observed for a in range(3) if a not in visited)
    report="yes" if len(seen)>=2 else ("no" if len(fields)==3 and all(x is not None for x in fields.values()) else "unknown")
    return dict(meters=travel,order=visited,report=report,witnesses=sorted(seen)[:2] if report=="yes" else [],
                witness_stations={name:seen[name][0] for name in sorted(seen)[:2]} if report=="yes" else {},
                observed_class_count=len({name for v in fields.values() if v for name in v}),
                unanswered_fields=3-sum(v is not None for v in fields.values()),
                reached_vertices=len(route), raw_complete=sum(v is not None for v in fields.values())==3)


def run(root):
    lock=json.loads((P/"freeze.json").read_text())
    for name,digest in lock["files"].items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
    fitting=json.loads((P/"fit.json").read_text())
    roster=fitting["roster"]; train=set(fitting["buildings"])
    holdout=split_ids(root,"val_unseen")
    assert not train.intersection(holdout) and holdout==lock["heldout_buildings"]
    prior=Prior(np.load(P/"law.npy"));houses=[];totals=Counter();all_names=set()
    for h in holdout:
        building=Building(root,h)
        rows=[]
        for j in building.jobs():
            geom=building.dist[np.ix_(j,j)]
            schedules=plan(geom,prior)
            outcomes={}
            for policy in POLICIES:
                out=episode(building,j,schedules,policy,roster)
                withheld={j[q+1] for q in range(3) if q not in out["order"]}
                assert episode(building,j,schedules,policy,roster,withheld)==out
                outcomes[policy]=out
            reference=outcomes["complete"]
            values=[building.publish.at(building.ids[q]) for q in j[1:4]]
            identities={n for d in values if d is not None for n in d}
            all_names.update(identities)
            for p,r in outcomes.items():
                assert reference["report"]==r["report"]
                if r["report"]=="yes":
                    assert len(set(r["witnesses"]))==2
                    for cat in r["witnesses"]:
                        assert cat in roster and any(values[k] and cat in values[k] and values[k][cat][0]==r["witness_stations"][cat]==building.ids[j[k+1]] for k in r["order"])
                elif r["report"]=="no":
                    assert len(r["order"])==3 and all(v is not None for v in values)
                assert r["meters"]+1e-7>=building.dist[j[0],j[-1]]
                assert r["meters"]<=reference["meters"]+max(geom.max()*6,1)
            totals["policy_episodes"]+=len(POLICIES)
            totals["raw_completions"]+=reference["raw_complete"]
            totals["disclosed_raw_stations"]+=sum(v is not None for v in values)
            totals["station_opportunities"]+=3
            rows.append(dict(nodes=[building.ids[k] for k in j],cost_prior=schedules[-1],outcomes=outcomes))
        aggregate={}
        for p in POLICIES:
            runs=[r["outcomes"][p] for r in rows]
            if runs:
                aggregate[p]=dict(mean_meters=float(np.mean([r['meters'] for r in runs])),
                    reported=Counter(r["report"] for r in runs),surveys=Counter(len(r["order"]) for r in runs),
                    partial_yes=sum(r["unanswered_fields"]>0 and r["report"]=="yes" for r in runs))
        houses.append(dict(building=h,included_viewpoints=len(building.ids),jobs=len(rows),aggregate=aggregate,rows=rows))
    kept=[s for s in houses if s["jobs"]]
    distances={p:[r["aggregate"][p]["mean_meters"] for r in kept] for p in POLICIES}
    mean={p:float(np.mean(v)) for p,v in distances.items()}
    rng=np.random.default_rng(20331107);samples=rng.integers(len(kept),size=(20000,len(kept)))
    ci={}
    for p in POLICIES[:-1]:
        changes=np.array(distances[p])-distances["adaptive"]
        ci[p]=dict(mean=float(np.mean(changes)),ci95=np.quantile(changes[samples].mean(1),[.025,.975]).tolist(),
            buildings_improve=int(sum(changes>1e-8)),buildings_tie=int(sum(abs(changes)<=1e-8)),buildings_harm=int(sum(changes < -1e-8)))
    result=dict(roster=roster,heldout_buildings=holdout,jobs=sum(s["jobs"] for s in houses),distinct_actual_names=len(all_names),
                mean_m=mean,baseline_minus_adaptive=ci,coverage=dict(totals),pass_primary=ci["best_order"]["ci95"][0]>0)
    (P/"episodes.json").write_text(json.dumps(houses,separators=(",",":"))+"\n")
    (P/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    par=argparse.ArgumentParser();par.add_argument("root",type=Path)
    run(par.parse_args().root)
