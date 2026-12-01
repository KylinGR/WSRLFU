"""Check every proposal with set intersections, every sealed prediction and read barriers."""
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import os
import numpy as np

from rank import load,run as run_rank,run_fold,save
from decide import run_outer
from geometry import run as propose


def audit_sensor(raw_area,out):
    raw=raw_area/"current_geometry";before=raw_area/"candidates"
    poison=out/"poisoned_current";after=out/"new_candidates"
    n=0;poisoned=0
    for path in raw.rglob("*"):
        if not path.is_file():continue
        assert path.name=="table.txt" or path.suffix==".pcd"
        dest=poison/path.relative_to(raw);dest.parent.mkdir(parents=True,exist_ok=True)
        os.link(path,dest)
        if path.suffix==".pcd":
            n+=1
            for suffix in (".anno","_GT.anno"):
                dest.with_name(dest.stem+suffix).write_bytes(b"POISON not a scene label\xff\n");poisoned+=1
    propose(poison,after)
    arrays=0
    for file in before.glob("*/*.npz"):
        with np.load(file) as old,np.load(after/file.relative_to(before)) as new:
            assert set(old.files)==set(new.files)
            for k in old.files:
                np.testing.assert_array_equal(old[k],new[k]);arrays+=1
    assert load(before/"coverage.json")==load(after/"coverage.json")
    return dict(supports=n,adversarial_annotation_files=poisoned,identical_array_count=arrays)


def audit_roles(work,out):
    seals=load(work/"sealed_decisions/sha256_all.json")
    scores=load(work/"blind_rankings/sha256_all.json")
    rooms=sorted(seals)
    subrankings=0
    for room in rooms:
        target=out/room;ev=target/"eval";lib=target/"library";ev.mkdir(parents=True);lib.mkdir()
        for other in rooms:
            if other!=room:
                (ev/other).symlink_to(work/"evaluation"/other,target_is_directory=True)
                (lib/(other+".json")).symlink_to(work/"library"/(other+".json"))
            else:
                # Any attempt to parse the withheld library or current evaluation files fails.
                (ev/other).mkdir();(lib/(other+".json")).write_bytes(b"\xffmalformed")
                for original in (work/"evaluation"/other).iterdir():
                    (ev/other/original.name).write_bytes(b"\xffmalformed")
        rebuilt=target/"ranks"
        h=run_rank(work/"dispatch",work/"candidates",lib,rebuilt,room)
        assert all(scores[k]==v for k,v in h.items())
        seal=run_outer(room,rebuilt,ev,work/"candidates",target/"sealed");assert seal==seals[room]
        # For this one dispatch, hide every preceding and subsequent work order too.
        # Its historical card and class name alone must suffice.
        for f in sorted((work/"dispatch"/room).glob("*.json")):
            prior,now=map(int,f.stem.split("_"));isolated=target/"queries"/f.stem/room
            isolated.mkdir(parents=True);(isolated/f.name).symlink_to(f)
            got=run_fold(room,room,isolated.parent,work/"candidates",lib,[r for r in rooms if r!=room])
            expected=[s for s in load(work/"blind_rankings"/room/"heldout.json") if s["now"]==now and s["old"]==prior]
            assert got==expected;subrankings+=1
    return dict(outer_plans_verified=len(rooms),heldout_or_calibration_rank_tables_verified=len(scores),
                isolated_dated_dispatches=subrankings)


def verify_scores(work,results):
    assembled=defaultdict(lambda:defaultdict(Counter));geo=Counter();matched=defaultdict(lambda:defaultdict(Counter))
    foreign_points=0;all_proposals=0;job_count=0;checks=0;armed=0;current_scenes=0
    for room,checksum in results["sealed_decision_sha256"].items():
        sealed=load(work/"sealed_decisions"/(room+".json"))["signed"]
        rows=load(work/"blind_rankings"/room/"heldout.json")
        assert len(rows)==len(sealed)
        valid={}
        for v in sorted({r["now"] for r in sealed}):
            current_scenes+=1;stem=work/"evaluation"/room/f"scene{v}"
            records=load(stem.with_suffix(".json"));author={}
            with np.load(stem.with_suffix(".npz")) as g:
                for rec in records:
                    author[rec["key"]]=set(g[rec["key"]].tolist())
            with np.load(work/"candidates"/room/f"scene{v}.npz") as pred:
                offsets=pred["offsets"];points=pred["ix"];planes=pred["plane"];xy=pred["center"]
            match=[];close=[]
            for j,(a,b) in enumerate(zip(offsets,offsets[1:])):
                c=set(points[a:b].tolist());assert len(c)==b-a
                good=set();near=set()
                for rec in records:
                    if rec["p"]!=planes[j] or sum((v-u)**2 for v,u in zip(rec["xy"],xy[j]))>.1**2:continue
                    near.add(rec["name"]);gt=author[rec["key"]]
                    n=len(gt.intersection(c));foreign_points+=1
                    if n/len(c)>=.5 and n/len(gt)>=.1:good.add(rec["name"])
                match.append(good);close.append(near);all_proposals+=1
            valid[v]=(set(r["name"] for r in records),match,close)
        oldnames=set(x["name"] for r in results["sealed_decision_sha256"] if r!=room for x in load(work/"library"/(r+".json")))
        for row in sealed:
            names,options,close=valid[row["now"]];n=row["name"];job_count+=1
            assert row["seen"]==(n in oldnames)
            geo.update(jobs=1,current_named=int(n in names),unwitnessed_name=int(n not in names),
                       proposal_oracle=int(any(n in s for s in options)),can_localize_center=int(any(n in s for s in close)),
                       no_proposal=int(not options))
            for arm,chosen in row["decisions"].items():
                case="defer" if chosen is None else "correct" if n in options[chosen] else "different_name" if options[chosen] else "unverified"
                for grp in (room,"all","seen_in_other_rooms" if row["seen"] else "unseen_in_other_rooms"):
                    cc=assembled[grp][arm];cc[case]+=1;cc["signed"]+=int(chosen is not None)
                checks+=1
        for target in ("fused_0.8","fused_0.9"):
            count=sum(x["decisions"][target] is not None for x in sealed)
            for arm in ("nearest","color","shape","previous_only","library_only","fused_plain","fused"):
                values=[(x["rank"][arm][2],i,x["rank"][arm][0]) for i,x in enumerate(rows) if x["rank"][arm] is not None]
                for _,i,k in sorted(values)[:count]:
                    name=rows[i]["name"];names,options,_=valid[rows[i]["now"]]
                    cc=matched[target][arm];cc["signed"]+=1;cc["correct"]+=int(name in options[k])
                    cc["current_unwitnessed"]+=int(name not in names)
                    if name not in options[k]:cc["different_name" if options[k] else "unverified"]+=1
    assert dict(geo)==results["cohorts"]["all"]
    for group,arms in assembled.items():
        for arm,vals in arms.items():
            for key in ("signed","correct","unverified","different_name","defer"):
                assert vals.get(key,0)==results["policies"][group][arm].get(key,0)
    return dict(verified_jobs=job_count,test_current_scenes=current_scenes,exact_candidate_masks=all_proposals,
                candidate_target_center_pairs=foreign_points,verified_arm_decisions=checks,
                matched_signature_budgets=matched)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("work",type=Path);ap.add_argument("results",type=Path)
    ap.add_argument("output",type=Path);a=ap.parse_args()
    with TemporaryDirectory(dir=a.work) as tmp:
        temp=Path(tmp);r={"evaluation":verify_scores(a.work,load(a.results)),
                           "fold_isolation":audit_roles(a.work,temp/"folds"),"sensor_isolation":audit_sensor(a.work,temp/"sensor")}
    save(a.output,r)
