"""Audit carried and reset paths on all physical origins with original upstream AVD dynamics."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from score_switch import load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"avd_recurrent_transfer"))
from collect import catalog

def run(a):
    data=load(a.seal);report=json.loads(a.scores.read_bytes())
    assert sha256(a.seal.read_bytes()).hexdigest()==report["source_sha256"]
    _,conf=catalog(a.repo);sys.path.insert(0,str(a.repo.resolve()))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    totals=Counter();registry={};seen={};validation=Counter()
    for key,c in data["cells"].items():
        room,old,new=key.split("/");old=int(old);new=int(new)
        if room not in registry:registry[room]=json.loads((a.data/room/"annotations_new.json").read_bytes())
        orig=data["original"][f"{room}/{old}"];names=orig["names"]
        env=ActiveVisualObjectSearchEnv();env.annotations=registry[room];env.object_proposal_detector="faster_rcnn"
        env.create_observation=lambda:None;env.write_out_statistics=lambda:None
        def replay(tape,o):
            k=(room,old,new,o,tuple(tuple(z) for z in tape))
            if k in seen:return seen[k]
            env.cur_image_name=names[o];env.ids=[old];env.target_object_id=old;env.target_object_idx=old-1
            env.nof_steps=0;env.done=False;env.pred_boundary_box=None;env.info={"success":False,"total_reward":0};env.set_of_visited_poses=set()
            def step(ac):
                return env.step([ac if 1<=ac<=4 else 0,ac-4 if ac>=5 else 0,int(ac==0)])
            f,ac,d=orig["paths"][str(o)][0];assert f==o and ac>0
            step(ac);assert env.cur_image_name==names[d]==names[tape[0][0]]
            env.ids=[new];env.target_object_id=new;env.target_object_idx=new-1
            for n,(fr,act,dest) in enumerate(tape,1):
                assert env.cur_image_name==names[fr]
                _,_,done,info=step(act)
                if dest>=0:assert env.cur_image_name==names[dest]
                if done or not act:assert n==len(tape);break
            if act:
                assert len(tape)==124 and not info["success"]
                status="open"
            else:status="correct" if info["success"] else "wrong"
            validation["distinct_origin_interface_paths"]+=1;validation["source_executed_actions_including_old_first"]+=1+n
            seen[k]=status
            return status
        for g in c["groups"]:
            before,after={},{}
            for o in g["origins"]:
                d=orig["paths"][str(o)][0][2]
                before[o]=replay(c["carry"][str(o)],o)
                after[o]=replay(c["reset"][str(d)],o)
            assert len(set(after.values()))==1
            for suite,j,o in g["jobs"]:
                totals["actual_carry_"+before[o]]+=1;totals["actual_reset_"+after[o]]+=1
                totals["reset_gains_success"]+=after[o]=="correct" and before[o]!="correct"
                totals["reset_loses_success"]+=after[o]!="correct" and before[o]=="correct"
                validation["official_switch_comparisons"]+=1
    assert all(report["metrics"]["all"][k]==v for k,v in totals.items())
    a.out.write_text(json.dumps(dict(cohort=data["cohort"],verified_checks=validation,actual_endpoints=totals,
                                 hash_of_scored_file=sha256(a.scores.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","seal","scores","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
