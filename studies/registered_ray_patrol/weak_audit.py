"""Independently enumerate attainable two-checkpoint scores and test the endpoint conventions."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
TRAINING={"office1-2","home1-2","corridor1-2"}
METHODS=("full","shared","separate","separate_identity")

def attainable(early, late, signed, mode):
    def contributions(keys):
        verified=[signed[i] for i in keys]
        return sum(i == 1 for i in verified), sum(i is None for i in verified)
    e,ne=contributions(early);l,nl=contributions(late)
    if mode=="separate" or (mode=="separate_identity" and early!=late):
        return {(e+i,l+j) for i in range(ne+1) for j in range(nl+1)}
    _,overlap=contributions(early&late)
    return {(e+i+k,l+j+k) for i,j,k in product(range(ne-overlap+1),range(nl-overlap+1),range(overlap+1))}

def universal(scores,preference):
    all_winners={0,1}
    fixed_outputs=set()
    for a,b in scores:
        if a>b:
            all_winners.intersection_update({0});fixed_outputs.add(0)
        elif b>a:
            all_winners.intersection_update({1});fixed_outputs.add(1)
        else:
            fixed_outputs.add(preference)
    return tuple(sorted(all_winners)), tuple(fixed_outputs) if len(fixed_outputs)==1 else ()

def units():
    from weak_optimality import bounds,eligible
    named=[
        ([(0,0),(1,0)],1,(0,),()), ([(0,0),(0,1)],0,(1,),()),
        ([(1,0),(0,1)],0,(),()), ([(2,2)],1,(0,1),(1,)),
        ([(2,1),(2,2)],0,(0,),(0,)),
    ]
    for scores, pref, weak, tie in named:
        assert universal(scores,pref)==(weak,tie)
    count=0
    for membership in product(range(4),repeat=3):
        early={j for j,v in enumerate(membership) if v&1}
        late={j for j,v in enumerate(membership) if v&2}
        for labels in product((0,1,None),repeat=3):
            for mode,pref in product(METHODS,(0,1)):
                signed=dict(enumerate(labels))
                combos=attainable(early,late,signed,mode)
                if mode in ("shared","full"):
                    missing=[j for j,v in signed.items() if v is None]
                    explicit=set()
                    for bits in product((0,1),repeat=len(missing)):
                        state=dict(signed);state.update(zip(missing,bits))
                        explicit.add((sum(state[j] for j in early),sum(state[j] for j in late)))
                    assert combos==explicit
                z=bounds(early,late,signed,mode)
                assert (eligible(z,pref,"weak"),eligible(z,pref,"tie_broken"))==universal(combos,pref)
                count+=1
    return len(named),count

def characterize(action):
    return (action["prior"][0],action["range"],action["mismatch"],action["agreement"][0])

def dissimilarity(x,y):
    p,r,m,h=x
    q,s,n,j=y
    return (float((p==0)!=(q==0))+0.5*float(p!=0 and -p==q)+abs(r-s)/5.5+abs(m-n)/.7+abs(h-j)/3)

def check_summary(agg):
    totals=agg["totals"]
    assert sum(v.get("tickets",0) for v in agg["visits"].values())==totals["tickets"]==479
    for key,value in totals.items():
        assert sum(v.get(key,0) for v in agg["visits"].values())==value
    assert len(agg["visits"])==12
    assert totals["different_strict_winners"]+totals["weak_only_endpoint_tie"]+totals["invariant_tie_broken_winner"]==479
    return {m:[totals[m+"_weak_certified"],totals[m+"_tie_broken_certified"]] for m in METHODS}

def main():
    a=json.loads((ROOT/"weak_optimality.json").read_text())
    summary=check_summary(a);unit_counts=units()
    raw=(ROOT/"measurements.json").read_bytes();assert hashlib.sha256(raw).hexdigest()==a["measurement_sha256"]
    rows=json.loads(raw)
    decision=json.loads((ROOT/"certificate_decisions.json").read_text())["k16_latent"]
    original={(r["visit"],r["query"]):r["actions"] for r in decision}
    bank={}
    for r in rows:
        if r["visit"] not in TRAINING:continue
        for x in r["menu"] or []:
            obs=x["paid"][0];reference=r["current"][0];identifier=(r["visit"],r["query"],x["station"])
            assert identifier not in bank
            bank[identifier]=(characterize(x), None if obs and not reference else int(obs!=0 and obs==reference))
    labels={i:z[1] for i,z in bank.items()};counts=Counter();corner_pairs=0
    for r in rows:
        if r["visit"] in TRAINING or not r["menu"]:continue
        idx=(r["visit"],r["query"]); menu=r["menu"]; pref=min(range(2),key=lambda j:(menu[j]["range"],j))
        support=[]
        for x in menu:
            feat=characterize(x);support.append(set(sorted(bank,key=lambda i:(dissimilarity(feat,bank[i][0]),i))[:16]))
        for method in METHODS:
            attainable_scores=attainable(*support,labels,method)
            corner_pairs+=len(attainable_scores)
            weak,tie=universal(attainable_scores,pref)
            counts[(r["visit"],method,"weak")]+=bool(weak)
            counts[(r["visit"],method,"tie_broken")]+=bool(tie)
            old=original[idx][{"shared":"paired","separate_identity":"independent_identity","separate":"independent","full":"full"}[method]]
            assert bool(tie)==old["cert"]
            if tie:assert old["action"]==tie[0]
    for name,v in a["visits"].items():
        for m,r in product(METHODS,("weak","tie_broken")):
            assert counts[name,m,r]==v.get(m+"_"+r+"_certified",0)
    out=dict(named_boundary_example_count=unit_counts[0],exhaustive_tiny_state_comparisons=unit_counts[1],distinct_attainable_score_pairs_enumerated_summed_over_1916_method_tickets=corner_pairs,calibration_record_count=len(bank),heldout_tickets=len(original),per_ticket_frozen_tie_comparisons=4*len(original),per_visit_definition_checks=len(a['visits'])*len(METHODS)*2,method_counts_weak_then_tie=summary,passed=True)
    (ROOT/"weak_audit.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(json.dumps(out,sort_keys=True))
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--summary-only']:
        print(json.dumps(check_summary(json.loads((ROOT/'weak_optimality.json').read_text())),sort_keys=True))
    else:main()
