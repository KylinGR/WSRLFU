"""Recalculate the native IoU and all issued movement commands in the reported matched-goal case."""
import argparse
from pathlib import Path
import json
import sys
from score_switch import load

ACTIONS=("sign","forward","backward","left","right","rotate_ccw","rotate_cw")

def check(a):
    from hashlib import sha256
    p=Path(__file__).resolve().parents[1]/"avd_recurrent_transfer";sys.path.insert(0,str(p))
    from collect import catalog
    _,manifest=catalog(a.repo)
    sys.path.insert(0,str(a.repo.resolve()))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    pair=json.loads(a.scope.read_bytes())["scope_comparison"];assert pair is not None
    data=load(a.seal);output=[]
    for tag in ("a","b"):
        case=pair[tag];room,old,new=case["room"],case["old_target"],case["new_target"]
        archive=data["original"][f"{room}/{old}"];names=archive["names"]
        ann=json.loads((a.data/room/"annotations_new.json").read_bytes())
        c=data["cells"][f"{room}/{old}/{new}"];origins=case["origins"]
        for o in origins:
            path=c["carry"][str(o)];full=archive["paths"][str(o)]
            env=ActiveVisualObjectSearchEnv();env.annotations=ann;env.object_proposal_detector="faster_rcnn"
            env.cur_image_name=names[o];env.nof_steps=0;env.done=False;env.info={"success":False,"total_reward":0}
            env.pred_boundary_box=None;env.set_of_visited_poses=set()
            env.create_observation=lambda:None;env.write_out_statistics=lambda:None
            def set_goal(g):
                env.target_object_name=next(name for name,i in manifest["instance_names"].items() if i==g)
                env.target_object_id=g;env.target_object_idx=g-1;env.ids=[g]
            def act(k):
                return env.step([k if 1<=k<=4 else 0,k-4 if k>=5 else 0,int(k==0)])
            set_goal(old);act(full[0][1]);assert env.cur_image_name==names[case["common_arrival"]]
            set_goal(new)
            for i,(fr,cmd,dst) in enumerate(path):
                assert env.cur_image_name==names[fr];_,_,terminated,info=act(cmd)
                if dst>=0:assert env.cur_image_name==names[dst]
            iou=None
            if not cmd:
                bbox=env.get_object_candidates();env.define_target_boundary([bbox[j][new-1] for j in range(4,8)],True)
                success,iou,_=env.check_proposal();assert bool(success)==bool(info["success"])
            outcome="correct" if info["success"] else ("open" if cmd else "wrong")
            assert outcome==case["outcomes"][origins.index(o)]
            output.append(dict(old_object=old,new_object=env.target_object_name,room=room,old_frame=names[o],
                         old_index=o,old_target_annotated=any(b[4]==old for b in ann[names[o]]["bounding_boxes"]),
                         incoming_command=ACTIONS[full[0][1]],common_arrival=names[case["common_arrival"]],
                         original_goal_onward_command=ACTIONS[full[1][1]],new_onward_command=ACTIONS[path[0][1]],
                         final_frame=env.cur_image_name,terminal_outcome=outcome,strict_instance_IoU=iou,
                         switched_actions=len(path),changed_camera_views=sum(fr!=d and d>=0 for fr,_,d in path)))
    a.out.write_text(json.dumps(dict(branches=output,native_source_sha256=sha256((a.repo/"ActiveVisualObjectSearch.py").read_bytes()).hexdigest(),
                                     selected_scope_sha256=sha256(a.scope.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","seal","scope","out"):p.add_argument(k,type=Path)
    check(p.parse_args())
