"""Open held-out annotations only after all blind decisions were sealed."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
from rank import load,save
from verification import Evaluator

def summarize(work):
    signed=work/"sealed_decisions";digests=load(signed/"sha256_all.json")
    lab=Evaluator(work/"evaluation",work/"candidates",digests)
    groups=defaultdict(lambda:defaultdict(Counter));cohorts=defaultdict(Counter);paired=defaultdict(Counter);params={}
    for room,checksum in digests.items():
        f=signed/(room+".json");assert hashlib.sha256(f.read_bytes()).hexdigest()==checksum
        payload=load(f);params[room]=payload["cutoffs"]
        for row in payload["signed"]:
            assert row["room"]==room
            name=row["name"];subset="seen_in_other_rooms" if row["seen"] else "unseen_in_other_rooms"
            verified,has,oracle,near=lab.state(row,None)
            for group in ("all",room,subset):
                cc=cohorts[group];cc.update(jobs=1,current_named=int(has),can_localize_center=int(near),proposal_oracle=int(oracle),
                                            no_proposal=int(not row["proposals"]),unwitnessed_name=int(not has))
            results={}
            for arm,idx in row["decisions"].items():
                outcome=lab.state(row,idx)[0];results[arm]=outcome
                for group in ("all",room,subset):
                    cc=groups[group][arm];cc["jobs"]+=1;cc[outcome]+=1
                    if idx is not None:
                        cc["signed"]+=1;cc["signed_name_unwitnessed"]+=int(not has)
                        cc["signed_name_witnessed"]+=int(has)
                        cc["signed_oracle_yes"]+=int(oracle)
                        cc["signed_oracle_no"]+=int(not oracle)
                        if has and outcome!="correct":cc["witnessed_name_wrong_or_unsupported"]+=1
                    else:cc["deferred_name_witnessed"]+=int(has);cc["deferred_name_unwitnessed"]+=int(not has)
            for key in ("nearest","color","shape","fused_plain","previous_only","library_only","fused_0.8","fused_0.9"):
                a,b=results["fused"],results[key]
                paired[key][("both_correct" if a==b=="correct" else "fused_only_correct" if a=="correct" else "comparator_only_correct" if b=="correct" else "neither_correct")]+=1
    for group,arms in groups.items():
        for counts in arms.values():
            counts=dict(counts)
            assert counts.get("signed",0)+counts.get("defer",0)==counts["jobs"]
            assert sum(counts.get(k,0) for k in ("correct","different_name","unverified","defer"))==counts["jobs"]
    return dict(cohorts=cohorts,policies=groups,paired_correct=paired,calibration_cutoffs=params,
                scene_geometry=load(work/"candidates/coverage.json"),sealed_decision_sha256=digests,
                blind_rank_sha256=load(work/"blind_rankings/sha256_all.json"))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("work",type=Path);ap.add_argument("output",type=Path);a=ap.parse_args()
    save(a.output,summarize(a.work))
