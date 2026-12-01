"""Adjudicate frozen requests on original current RGBs and native instance masks."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare import Source,public_directory,orders
from actor import MODES


def planned_views(plans):
    return {(t["current"],f) for regime in plans.values() for t in regime.values()
            for arm in t["arms"].values() for f in arm["frames"]}


def names_for(bag,frame):
    pre=f"starbench_data/{bag}/0/Action_{frame:04d}_0_"
    return pre+"normal.png",pre+"seg_inst.png"


def decode_views(work,plans):
    root=work/"extracted";catalog=sorted(planned_views(plans))
    missing_labels=set()
    bybag=defaultdict(set)
    for b,f in catalog:bybag[b].add(f)
    visible={};per_record=[];full_reference={}
    for bag,selected in bybag.items():
        folder=root/"starbench_data"/bag/"0"
        table={int(k):np.rint(np.asarray(v)*255).astype(np.uint8) for k,v in
               json.loads((folder/"instance_colors.json").read_bytes()).items()}
        native=json.loads((folder/"gt_annotations.json").read_bytes())
        full_reference[bag]={n["prefab_name"] for row in native for n in row["frame_nodes"]}
        indexed={r["frame_idx"]:r["frame_nodes"] for r in native}
        for f in sorted(selected):
            if f not in indexed:missing_labels.add((bag,f))
            rp,mp=[root/n for n in names_for(bag,f)]
            with Image.open(rp) as image:rgb=np.asarray(image.convert("RGB"))
            with Image.open(mp) as image:mask=np.asarray(image.convert("RGB"))
            assert rgb.shape==mask.shape and rgb.ndim==3 and rgb.shape[-1]==3
            codes=mask.astype(np.uint32) @ np.array([65536,256,1],dtype=np.uint32)
            xx,nn=np.unique(codes,return_counts=True); size=dict(zip(xx,nn))
            frame_nodes=indexed.get(f,[])
            found=defaultdict(set)
            emitted=Counter()
            for n in frame_nodes:
                color=table[n["id"]]
                encoded=int(color[0])*65536+int(color[1])*256+int(color[2])
                if size.get(encoded,0)>=20 and n["prefab_name"]:
                    emitted[encoded]+=1
                    found[n["class_name"]].add(n["prefab_name"])
            assert max(emitted.values(),default=0)<=1
            visible[bag,f]=found
            per_record.append((bag,f,sha256(rgb.tobytes()).hexdigest(),sha256(mask.tobytes()).hexdigest()))
    assert set(visible)==set(catalog)
    manifest=sha256(json.dumps(sorted(per_record),separators=(",",":")).encode()).hexdigest()
    return visible,full_reference,len(catalog),manifest,missing_labels


def run(work,seal,output):
    plans=json.loads(gzip.decompress(seal.read_bytes()))
    raw=orders(work/"tasks.zip")
    hidden={uid:x["tasks"][0]["instance_name"] for uid,x in raw.items()}
    vis,full,nframes,frame_digest,missing_labels=decode_views(work,plans)
    outcomes={}; result={}
    for regime,items in plans.items():
        groups=defaultdict(lambda:defaultdict(Counter))
        entries=defaultdict(dict)
        for uid,trial in items.items():
            answer=hidden[uid];bag=trial["current"];klass=trial["query_class"]
            groupnames=("all",trial["relation"],"requested-tape-current" if trial["requested_time_is_current_tape"] else "requested-tape-distinct")
            for mode,arm in trial["arms"].items():
                proposed=arm["chosen"];spent=[];hit=False;signed=None;max_count=0
                for f in arm["frames"]:
                    seen=vis[bag,f].get(klass,set())
                    spent.append(f);hit|=answer in seen;max_count=max(max_count,len(seen))
                    if proposed is not None and proposed in seen:
                        signed=proposed;break
                rec=Counter()
                rec.update(orders=1,history_correct=proposed==answer,history_wrong=proposed is not None and proposed!=answer,
                           history_open=proposed is None,no_relation_witness=not arm["options"],
                           multiple_history_options=len(arm["options"])>1,
                           no_historical_anchor=arm["source"] is None,
                           paid_frames_without_publisher_frame_annotation=sum((bag,f) in missing_labels for f in spent),
                           correct_current=signed==answer,wrong_current=signed is not None and signed!=answer,
                           unresolved_current=signed is None,purchases=len(spent),target_in_acquired=hit,
                           saw_no_object_of_class=max_count==0,saw_multiple_same_class=max_count>1,
                           annotated_target_in_publisher_current_route=answer in full[bag],
                           history_date_reads=trial["lookups"],history_unique_tapes=trial["unique_tapes"],
                           one_date_reads=trial["lazy_lookups"],historical_execution_tape=trial["reused_current"])
                for group in groupnames:groups[group][mode].update(rec)
                entries[mode][uid]=dict(first=spent[0],spent=spent,signed=signed,
                     chosen=proposed,correct=signed==answer,hit=hit,historical_correct=proposed==answer)
        comparisons={}
        for m,vv in entries.items():
            diff=Counter()
            for uid,v in vv.items():
                a=entries["dated"][uid]
                diff["first_request_changed"]+=a["first"]!=v["first"]
                diff["actual_purchased_sets_changed"]+=set(a["spent"])!=set(v["spent"])
                diff["changed_committed_identity"]+=a["chosen"]!=v["chosen"]
                diff["dated_only_correct_history"]+=a["historical_correct"] and not v["historical_correct"]
                diff["comparator_only_correct_history"]+=v["historical_correct"] and not a["historical_correct"]
                diff["dated_only_correct_current"]+=a["correct"] and not v["correct"]
                diff["comparator_only_correct_current"]+=v["correct"] and not a["correct"]
                diff["dated_only_current_coverage"]+=a["hit"] and not v["hit"]
                diff["comparator_only_current_coverage"]+=v["hit"] and not a["hit"]
            comparisons[m]=dict(diff)
        result[regime]=dict(groups=groups,paired_against_dated=comparisons)
    out=dict(policies=result,unique_selected_frames_without_publisher_frame_annotation=len(missing_labels),source_images=nframes,source_instance_masks=nframes,frame_manifest_sha256=frame_digest,
             sealed_actor_plans_sha256=sha256(seal.read_bytes()).hexdigest(),
             official_task_archive_sha256=sha256((work/"tasks.zip").read_bytes()).hexdigest())
    output.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("fetch","score"));ap.add_argument("work",type=Path);ap.add_argument("plans",type=Path)
    ap.add_argument("--out",type=Path);ap.add_argument("--archive",type=Path);ap.add_argument("--workers",type=int,default=12)
    a=ap.parse_args()
    if a.mode=="fetch":
        src=Source(a.work/"extracted",a.archive or public_directory(a.work),not a.archive)
        plans=json.loads(gzip.decompress(a.plans.read_bytes()))
        names=[p for bag,f in sorted(planned_views(plans)) for p in names_for(bag,f)]
        with ThreadPoolExecutor(a.workers) as pool:
            for i,_ in enumerate(pool.map(src.get,names),1):
                if i%50==0:print(i,len(names),flush=True)
    else:
        if not a.out:ap.error("--out required")
        run(a.work,a.plans,a.out)
