"""Replay all distinct catalog paths in upstream AVD dynamics and check both final label criteria."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from transfer_score import aliases, catalog, load


def audit(a):
    raw=load(a.traces)
    expected=json.loads(a.results.read_bytes())
    assert expected["trace_sha256"]==sha256(a.traces.read_bytes()).hexdigest()
    _,conf=catalog(a.repo)
    sys.path.insert(0,str(a.repo.resolve()))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    rooms={r["ticket"][4] for r in raw["never"]}
    annotations={s:json.loads((a.data/s/"annotations_new.json").read_bytes()) for s in rooms}
    checks=Counter(); decisions={}; committed={}
    for mode in ("never","once","detector"):
        counts=Counter();changes=Counter()
        for r in raw[mode]:
            suite,idx,obj,start,s=r["ticket"]
            key=(s,obj,start,tuple(tuple(row) for row in r["events"]))
            if key not in decisions:
                env=ActiveVisualObjectSearchEnv()
                env.object_proposal_detector="faster_rcnn";env.ids=list(aliases(conf,obj))
                env.target_object_id=obj;env.target_object_idx=obj-1;env.annotations=annotations[s]
                env.cur_image_name=start;env.pred_boundary_box=None;env.target_boundary_defined=False
                env.nof_steps=0;env.done=False;env.info={"success":False,"total_reward":0};env.set_of_visited_poses=set()
                env.create_observation=lambda:None;env.write_out_statistics=lambda:None
                for n,(fr,orig,act,dest) in enumerate(r["events"],1):
                    assert fr==env.cur_image_name
                    cmd=[act if 1<=act<=4 else 0,act-4 if act>=5 else 0,int(not act)]
                    if orig!=act:assert orig==0 and act>0 and dest!=fr and r["first"]["step"]==n
                    _,_,done,info=env.step(cmd)
                    if act:assert dest==env.cur_image_name
                    if done or not act:assert n==len(r["events"]);break
                native=bool(info["success"])
                strict=False
                if not act:
                    proposal=env.get_object_candidates()
                    box=[proposal[i][obj-1] for i in range(4,8)]
                    env.define_target_boundary(box,True);env.ids=[obj]
                    strict=bool(env.pred_boundary_box is not None and env.check_proposal()[0])
                else:
                    assert n==125 and not native
                o=tuple("correct" if accepted else ("open" if act else "wrong") for accepted in (native,strict))
                checks["distinct_source_trajectories"]+=1;checks["distinct_source_action_steps"]+=n
                decisions[key]=(o,n)
            result,n=decisions[key]
            if mode=="never":committed[suite,idx]=result
            counts["steps"]+=n
            for j,crit in enumerate(("native","exact")):
                counts[crit+"_"+result[j]]+=1;changes[crit+"/"+committed[suite,idx][j]+"_to_"+result[j]]+=1
        ref=expected["metrics"][mode]["jobs"]
        assert dict(changes)==ref["transitions"]
        assert all(ref["counts"][k]==v for k,v in counts.items())
        checks["verified_official_method_jobs"]+=len(raw[mode])
    a.out.write_text(json.dumps(dict(checks=checks,original_environment_sha256=sha256((a.repo/"ActiveVisualObjectSearch.py").read_bytes()).hexdigest(),
                  results_sha256=sha256(a.results.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","traces","results","out"):
        p.add_argument(k,type=Path)
    audit(p.parse_args())
