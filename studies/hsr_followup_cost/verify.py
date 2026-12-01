"""Independently rebuild every continuation purchase and price arbitrary nonuniform jobs."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
from followup import raw_witnesses, response
from run import source_index


def reconstruct(scenes, known, names, events, room):
    centers = {n:k["center"] for n,k in known.items() if k}
    active = {n:True for n in names}
    receipts = {}
    ledger = []
    for index, scene in enumerate(scenes):
        visit = scene["visit"]
        remaining = {n for n in names if active[n]}
        found = {}
        opened = set()
        rank = {}
        for n in names:
            rank[n] = sorted((int(p) for p in scene["planes"]),
                             key=lambda p:(math.dist(centers[n],scene["planes"][str(p)]["table"][:3]),p))
        for _ in range(1 if index == 0 else 2):
            requests = {n:next((p for p in rank[n] if p not in opened),None) for n in remaining}
            requested = {n:p for n,p in requests.items() if p is not None}
            acquired = set(requested.values())
            if not acquired:
                break
            for n in sorted(set(names)-set(found)):
                eligible = acquired.intersection(events.get((room,visit,n),{}))
                if not eligible:
                    continue
                own = requested.get(n)
                found[n] = own if own in eligible else next(p for p in rank[n] if p in eligible)
            remaining -= set(found)
            opened |= acquired
        for n, p in found.items():
            centers[n] = scene["planes"][str(p)]["table"][:3]
            active[n] = True
            receipts[visit,n] = p
        if index == 0:
            active = {n:n in found for n in names}
        ledger.append((visit,sorted(opened)))
    return ledger,receipts


def tariff_test(jobs):
    count = 0
    maximum_gap = 0
    b = {key: {"W": (i*7)%19, "M": (i*13)%17, "B": (i*11)%5,
               "h":[(j*i+1)%4 for j in range(len(job["future"]))]}
         for i,(key,job) in enumerate(sorted(jobs.items()),1)}
    price = {"|".join(map(str,k)):d for k,d in b.items()}
    for horizon in (1,2,None):
        reported = response(jobs,horizon,price)["sharp_saving_interval"]
        attained = {}
        for endpoint in (0,1):
            total = 0
            for key,j in jobs.items():
                rows = j["future"] if horizon is None else j["future"][:horizon]
                price_row = b[key]
                wait = 0
                notified = False
                for step in rows:
                    wait += 1
                    if step["acquired"]:
                        notified = True
                        break
                present = j["due_witness"] or endpoint
                terminal_loss = price_row["W"]*present
                open_loss = price_row["M"] + sum(price_row["h"][:wait]) - price_row["B"]*notified
                total += terminal_loss - open_loss
            attained[endpoint] = total
        assert [attained[0],attained[1]] == reported
        coefs = np.array([b[key]["W"] for key in jobs])
        bounds = [(row["due_witness"],1) for row in jobs.values()]
        lo = linprog(coefs,bounds=bounds,method="highs")
        hi = linprog(-coefs,bounds=bounds,method="highs")
        assert lo.success and hi.success
        err = abs((reported[1]-reported[0])-(-hi.fun-lo.fun))
        assert err <= 1e-8
        maximum_gap=max(maximum_gap,err)
        count += 1
    return {"heterogeneous_linear_programs":2*count,"attaining_endpoint_checks":2*count,
            "maximum_interval_width_error":maximum_gap}


def audit(archive, observations, trace, result):
    visits = defaultdict(list)
    for v in json.loads(observations.read_bytes())["visits"].values():
        visits[v["room"]].append(v)
    for scenes in visits.values():
        scenes.sort(key=lambda v:v["visit"])
    events,broad,_ = raw_witnesses(archive)
    old = json.loads(gzip.decompress(trace.read_bytes()))["H2/shared/2/dormant"]
    ledger=[]
    jobs={}
    peer_reads=Counter()
    for ref in old:
        room, a = ref["room"], ref["anchor"]
        scenes = visits[room]
        i = next(i for i,v in enumerate(scenes) if v["visit"]==a)
        names = [n["name"] for n in ref["names"]]
        rows,hits = reconstruct(scenes[i+1:],source_index(scenes[i]),names,events,room)
        assert [ps for v,ps in rows[:3]] == ref["opened"]
        ledger.extend((room,a,v,ps) for v,ps in rows)
        for t,(v,ps) in enumerate(rows):
            peer_reads["prefix" if t==0 else "original_followup" if t<=2 else "continuation"] += len(ps)
        for orig in ref["names"]:
            if not orig["target"]:
                continue
            name = orig["name"]
            for step in orig["dates"][1:]:
                if step["answer"]!="gone":
                    continue
                dv=step["visit"]
                future=[dict(visit=v,acquired=(v,name) in hits,ceiling=bool(events.get((room,v,name))),
                             room_witness=bool(broad.get((room,v,name)))) for v,_ in rows if v>dv]
                jobs[room,a,name,dv]=dict(due_witness=int(bool(broad.get((room,dv,name)))),future=future)
    official = json.loads(result.read_bytes())
    sha=hashlib.sha256(json.dumps(sorted(ledger)).encode()).hexdigest()
    assert sha==official["source"]["paid_schedules_sha256"]
    for key in peer_reads:
        assert peer_reads[key]==official["source"]["paid_bundle_and_byte_ledger"][key+"_surfaces"]
    windows = 0
    for k in (1,2,None):
        outcome=official["horizons"]["all"][str(k) if k else "recording_end"]
        rows=[(j["future"][:k] if k else j["future"]) for j in jobs.values()]
        firsts=Counter()
        waiting=0
        for steps in rows:
            for j,step in enumerate(steps,1):
                waiting+=1
                if step["acquired"]:
                    firsts[str(j)]+=1
                    break
        assert dict(firsts)==outcome["first_acquired_notifications_by_ordinal"]
        assert waiting==outcome["counts"]["sum_waited_patrols"]
        windows+=1
    return dict(cohort_schedules=len(old), dated_service_windows=len(ledger),
                verified_surface_purchases=sum(peer_reads.values()), matched_source_due_orders=len(jobs),
                reconstructed_window_checks=windows,paid_schedule_sha256=sha,**tariff_test(jobs))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ("archive","observations","trace","results","output"):
        ap.add_argument(field,type=Path)
    a=ap.parse_args()
    out=audit(a.archive,a.observations,a.trace,a.results)
    a.output.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
