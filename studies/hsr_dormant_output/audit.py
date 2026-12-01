"""Audit the public HSR output-only counterfactual using a freshly rebuilt frozen trace."""
from collections import Counter
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def summarize(episodes):
    counts=Counter();actions=[];positive=set();alljobs=set();pairs=set();current=set();originsets=set()
    for ep in episodes:
        room=ep["room"];t=ep["anchor"]
        counts["cohorts"]+=1
        assert [c["bundles"] for c in ep["costs"]]==[len(reads) for reads in ep["opened"]]
        for stage,(cost,opened) in enumerate(zip(ep["costs"],ep["opened"])):
            period="prefix" if stage==0 else "later"
            for key in ("bundles","requests","bytes"):counts[period+"_"+key]+=cost.get(key,0)
        actioncopy=deepcopy(ep)
        for origin,clean in zip(ep["names"],actioncopy["names"]):
            counts["origins"]+=1
            if origin["target"]:
                counts["matched_origins"]+=1;originsets.add((room,origin["name"]))
            for datum,r in zip(origin["dates"][1:],clean["dates"][1:]):
                answer=r.pop("answer")
                if not origin["target"]:continue
                n=origin["name"];key=(room,t,n,datum["visit"])
                assert key not in alljobs;alljobs.add(key);pairs.add((room,n,datum["visit"]))
                hit=datum["hit_plane"] is not None;seen=bool(datum["seen_in_audit"])
                assert (answer=="current")==hit
                if hit:
                    assert datum["hit_plane"] in datum["seen_in_audit"]
                    positive.add(key);current.add((room,n,datum["visit"]))
                counts[answer]+=1
                counts[answer+("_witnessed" if seen else "_unwitnessed")]+=1
                counts["exhaustive_current_witness"]+=int(seen)
                counts["passive_revivals"]+=int(hit and not datum["active_start"])
                counts["peer_signed"]+=int(hit and datum["how"]=="peer")
        actions.append(actioncopy)
    return dict(counts=dict(counts),distinct_origin_room_names=len(originsets),distinct_future_room_name_dates=len(pairs),
                distinct_signed_room_name_dates=len(current),frozen_trace_except_output_sha256=sha(actions),
                pooled_surface_ids_sha256=sha([ep["opened"] for ep in episodes]),signed_ids_sha256=sha(sorted(positive))),alljobs,positive

def run(source,public):
    data=json.loads(gzip.decompress(source.read_bytes()))
    pub=json.loads(public.read_bytes());prefix="H2/shared/2/"
    dormant=data[prefix+"dormant"];changed=deepcopy(dormant);transition=Counter()
    other_elems_before=sha(dormant)
    for ep in changed:
        for origin in ep["names"]:
            if not origin["target"]:continue
            for datum in origin["dates"][1:]:
                if datum["answer"]=="gone":
                    assert not datum["active_start"] and not datum["asked"] and datum["hit_plane"] is None
                    datum["answer"]="open"
                    transition["directly_contradicted" if datum["seen_in_audit"] else "no_current_witness"]+=1
    assert other_elems_before==sha(dormant)
    raw_changes=0
    def check_values(a,b,field=None):
        nonlocal raw_changes
        if isinstance(a,dict):
            assert set(a)==set(b)
            for key in a:check_values(a[key],b[key],key)
        elif isinstance(a,list):
            assert len(a)==len(b)
            for old,new in zip(a,b):check_values(old,new)
        elif a!=b:
            assert field=="answer" and a=="gone" and b=="open"
            raw_changes+=1
    check_values(dormant,changed)
    assert raw_changes==sum(transition.values())
    out={};jobs={};signed={}
    for name,records in (("dormant",dormant),("dormant_unknown",changed),("pending",data[prefix+"pending"]),("fresh",data[prefix+"fresh"])):
        out[name],jobs[name],signed[name]=summarize(records)
        if name!="dormant_unknown":
            stored=pub["conditions"][prefix+name];c=out[name]["counts"]
            assert c["current"]==stored["all"]["later_signed"] and c["later_bytes"]==stored["costs"]["future_bytes"]
            assert c.get("gone_witnessed",0)==stored["all"].get("gone_refuted_at_its_own_date",0)
    ref=out["dormant"]
    assert all(out["dormant_unknown"][k]==ref[k] for k in ("frozen_trace_except_output_sha256","pooled_surface_ids_sha256","signed_ids_sha256"))
    assert all(j==jobs["dormant"] for j in jobs.values())
    assert signed["dormant"]==signed["dormant_unknown"]==signed["pending"]
    for group in out.values():
        c=group["counts"];assert c["origins"]==88 and c["matched_origins"]==35 and c["exhaustive_current_witness"]==37
        assert sum(c.get(k,0) for k in ("open","gone","current"))==70
    return dict(source_traces_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_summary_sha256=hashlib.sha256(public.read_bytes()).hexdigest(),
                same_requests=len(jobs["dormant"]),all_modified_leaf_fields=raw_changes,transitions=dict(transition),arms=out,
                fresh_only_current=len(signed["fresh"]-signed["dormant"]),dormant_only_current_vs_fresh=len(signed["dormant"]-signed["fresh"]))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("trace",type=Path);ap.add_argument("public_summary",type=Path);ap.add_argument("out",type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(run(a.trace,a.public_summary),indent=2,sort_keys=True)+"\n")
