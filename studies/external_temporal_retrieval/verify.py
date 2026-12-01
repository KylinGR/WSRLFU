"""Independently reconstruct historical membership and current image-qualified reports."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from PIL import Image
from prepare import orders,pose_member


def historical_candidates(bags,required,root):
    result={}
    for bag in sorted(bags):
        current=root/"starbench_data"/bag/"0"
        g=json.loads((current/"graph.json").read_bytes())
        annotated=json.loads((current/"gt_annotations.json").read_bytes())
        id_node={n["id"]:n for n in g["nodes"]}
        observed=defaultdict(set)
        for f in annotated:
            for n in f["frame_nodes"]:
                observed[n["id"]].add(f["frame_idx"])
        for klass,land in required:
            qualified=set()
            for edge in g["edges"]:
                if edge["relation_type"]!="ON" or edge["to_id"]!=land:continue
                obj=edge["from_id"];n=id_node[obj]
                if n["class_name"]!=klass or not n["prefab_name"]:continue
                if not observed[obj].isdisjoint(observed[land]):qualified.add(n["prefab_name"])
            result[(bag,klass,land)]=qualified
    return result


def verify(work,planpath,rawresult):
    trace=json.loads(gzip.decompress(planpath.read_bytes()))
    result=json.loads(rawresult.read_bytes())
    assert hashlib.sha256(planpath.read_bytes()).hexdigest()==result["sealed_actor_plans_sha256"]
    tasks=orders(work/"tasks.zip");root=work/"extracted"
    bags={bag for t in tasks.values() for bag in t["bagnames"]}
    cases={(t["tasks"][0]["instance_class"],t["tasks"][0]["spatial_cue_in_mem"][1]) for t in tasks.values()}
    table=historical_candidates(bags,cases,root); mask_cache={}; annotation_cache={}; frame_checks=0
    for regime,receipt in trace.items():
        output=defaultdict(Counter)
        for uid,trial in receipt.items():
            task=tasks[uid];q=task["tasks"][0];cls=q["instance_class"]
            when=tuple(q["temporal_cue_in_mem"]);rel,which=q["spatial_cue_in_mem"]
            entries=[(tuple(t),table[b,cls,which] if rel=='on' else set()) for b,t in task["bag_time_mapping"][:-1]
                     if regime=="all_preexecution" or b!=trial["current"]]
            found=dict(entries).get(when,set())
            nonempty=[(t,fs) for t,fs in entries if fs]
            before=[(t,fs) for t,fs in nonempty if t<=when]
            possible={"dated":found,"first_tie":found,"landmark":set(),"uniform":set(),
                      "last_positive":nonempty[-1][1] if nonempty else set(),
                      "backtrack":before[-1][1] if before else set(),
                      "latest":entries[-1][1] if entries else set(),
                      "union":{n for _,ns in entries for n in ns}}
            current=trial["current"]
            if current not in annotation_cache:
                folder=root/"starbench_data"/current/"0"
                native=json.loads((folder/"gt_annotations.json").read_bytes())
                colors=json.loads((folder/"instance_colors.json").read_bytes())
                annotations={row["frame_idx"]:[(n["class_name"],n["prefab_name"],
                    tuple(round(v*255) for v in colors[str(n["id"])])) for n in row["frame_nodes"]] for row in native}
                annotation_cache[current]=annotations
            for mode,arm in trial["arms"].items():
                assert set(arm["options"])==possible[mode]
                known=arm["options"]
                chosen=known[0] if len(known)==1 or (known and mode=="first_tie") else None
                assert chosen==arm["chosen"]
                out=output[mode];correct=q["instance_name"]; signed=None; hit=False
                for f in arm["frames"]:
                    if (current,f) not in mask_cache:
                        file=root/"starbench_data"/current/"0"/f"Action_{f:04d}_0_seg_inst.png"
                        with Image.open(file) as im:
                            rgb=im.convert("RGB");palette={v:n for n,v in rgb.getcolors(rgb.width*rgb.height)}
                        mask_cache[current,f]={(c,n) for c,n,col in annotation_cache[current].get(f,[]) if palette.get(col,0)>=20}
                    obs=mask_cache[current,f];out["purchases"]+=1;frame_checks+=1
                    hit|=(cls,correct) in obs
                    if chosen is not None and (cls,chosen) in obs:
                        signed=chosen;break
                out["correct_current"]+=signed==correct
                out["wrong_current"]+=signed is not None and signed!=correct
                out["unresolved_current"]+=signed is None
                out["history_correct"]+=chosen==correct
                out["history_wrong"]+=chosen is not None and chosen!=correct
                out["history_open"]+=chosen is None
                out["target_in_acquired"]+=hit
        for mode,totals in output.items():
            assert all(result["policies"][regime]["groups"]["all"][mode][k]==v for k,v in totals.items())
    return dict(verified_task_uids=len(tasks),source_tapes=len(bags),structural_pairs=len(cases),
                history_policy_checks=sum(len(v)*8 for v in trace.values()),cold_acquisition_decisions=frame_checks,
                independent_current_mask_reads=len(mask_cache),result_sha256=hashlib.sha256(rawresult.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","plans","results","out"):p.add_argument(name,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(verify(a.work,a.plans,a.results),sort_keys=True,indent=2)+"\n")
