"""Recover all work orders counted as exact successes with opposite old visibility."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from collect import catalog

ACTIONS=("sign","forward","backward","left","right","rotate_ccw","rotate_cw")


def investigate(a):
    jobs,config=catalog(a.repo)
    sys.path.insert(0,str(a.repo.resolve()))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    bycase=json.loads((a.traces/"index.json").read_bytes())
    details=json.loads(gzip.decompress(a.details.read_bytes()))
    exact={(r["suite"],r["idx"]):r for r in details}
    rows=[];tot=Counter();multiplicity=Counter((s,o,fr) for (s,o),jr in jobs.items() for su,i,fr in jr)
    for (scene,obj),roster in sorted(jobs.items()):
        task=scene+"-"+str(obj)
        table=bycase[task];names=table["names"];index={fr:i for i,fr in enumerate(names)}
        file=a.traces/(task+".npy");mat=np.load(file,allow_pickle=False)
        assert hashlib.sha256(mat.tobytes()).hexdigest()==table["action_table_sha256"]
        path=a.data/scene
        ann=json.loads((path/"annotations_new.json").read_bytes())
        pose={p.image_name:p for p in loadmat(path/"image_structs.mat",squeeze_me=True,struct_as_record=False)["image_structs"]}
        first=defaultdict(list)
        for old,act in enumerate(mat[:,0]):
            if act>0:
                dest=ann[names[old]][ACTIONS[act]]
                if dest and dest!=names[old]:first[dest,table["initial_proposal_available"][old]].append(old)

        def boxes(fr):
            return [b for b in ann[fr]["bounding_boxes"] if b[4]==obj]

        def trace(old):
            fr=names[old];physical=[];commands=[]
            for v in mat[old]:
                if v<0:break
                act=int(v);commands.append(ACTIONS[act])
                if act==0:
                    physical.append(None);break
                fr=ann[fr][ACTIONS[act]] or fr
                physical.append(fr)
            return physical,commands

        def source_verify(old):
            env=ActiveVisualObjectSearchEnv()
            env.cur_image_name=names[old];env.object_proposal_detector="faster_rcnn";env.annotations=ann
            env.target_object_idx=obj-1;env.target_object_id=obj;env.ids=[obj]
            env.nof_steps=0;env.done=False;env.pred_boundary_box=None;env.set_of_visited_poses=set()
            env.create_observation=lambda:None;env.write_out_statistics=lambda:None
            actual=[]
            for act in mat[old]:
                assert act>=0
                cmd=[int(act) if 1<=act<=4 else 0,int(act)-4 if act>=5 else 0,int(not act)]
                _,_,done,info=env.step(cmd)
                actual.append(None if not act else env.cur_image_name)
                if done or not act:break
            assert actual==trace(old)[0] and info["success"] and mat[old,len(actual)-1]==0
            proposals=env.get_object_candidates()
            env.define_target_boundary([proposals[j][obj-1] for j in range(4,8)],True)
            ok,iou,_=env.check_proposal()
            assert ok and iou>.3
            return float(iou)

        for suite,idx,fr in roster:
            tot["visited"]+=1;old=index[fr];r=exact[suite,idx]
            if not r["exact"]:continue
            physical,commands=trace(old)
            assert r["old"]==old and r["n"]==len(physical)
            if physical[0] is None or physical[0]==fr:continue
            pool=first[physical[0],table["initial_proposal_available"][old]]
            truth=[bool(boxes(names[c])) for c in pool]
            if set(truth)!={True,False}:continue
            if any(trace(c)[0]!=physical for c in pool):continue
            cur=physical[0];terminal=physical[-2]
            assert terminal==names[r["terminal"]]
            suffix=physical[1:];ccs={tuple(trace(c)[1][1:]) for c in pool}
            values={source_verify(c) for c in pool};assert len(values)==1
            start_commands={trace(c)[1][0] for c in pool}
            options=[]
            for c in pool:
                ob=names[c];bb=boxes(ob)
                options.append(dict(index=c,frame=ob,station=int(pose[ob].cluster_id),exact_target_annotation=bool(bb),
                     source_boxes_xyxy=[b[:4] for b in bb],annotation_difficulty=[b[5] for b in bb],
                     original_incoming_command=trace(c)[1][0],actual_start=(old==c)))
            prev=cur;motion=Counter()
            for cmd,dest in zip(commands[1:],suffix):
                if dest is None:motion["signs"]+=1;continue
                motion["movement_commands"]+=1
                motion["changed_view"]+=dest!=prev
                motion["changed_acquisition_station"]+=int(pose[dest].cluster_id)!=int(pose[prev].cluster_id)
                motion["lack_of_displacement"]+=dest==prev
                prev=dest
            rows.append(dict(suite=suite,catalog_index_zero_based=idx,room=scene,requested_id=obj,
                requested_name=next(n for n,v in config["instance_names"].items() if v==obj),
                start_index=old,start_frame=fr,identical_catalog_start_multiplicity=multiplicity[scene,obj,fr],
                retained_original_detector_bit=table["initial_proposal_available"][old],
                common_arrival_index=index[cur],common_arrival=cur,common_arrival_station=int(pose[cur].cluster_id),
                old_views=options,initial_command_varies=len(start_commands)>1,
                common_physical_suffix_sha256=hashlib.sha256(json.dumps(suffix,separators=(",",":")).encode()).hexdigest(),
                suffix_action_counts=dict(motion),same_discrete_commands_after_merge=len(ccs)==1,
                common_command_prefix=commands[1:4] if len(ccs)==1 else None,
                suffix_command_histogram=dict(Counter(commands[1:])) if len(ccs)==1 else None,
                terminal_frame=terminal,terminal_station=int(pose[terminal].cluster_id),terminal_exact_IoU=values.pop(),
                entire_job_actions=len(physical),verified_original_source_paths=len(pool)))
    expected=json.loads(a.reference.read_bytes())["cells"]["jobs/125/bit/all"]["opposite_exact_success_without_recovery"]
    assert len(rows)==expected==4 and tot["visited"]==1930
    key=lambda r:(r["room"],r["requested_id"],r["start_frame"])
    rows.sort(key=lambda r:(r["suite"],r["catalog_index_zero_based"]))
    result=dict(original_catalog_jobs=tot["visited"],recovered_rows=len(rows),distinct_nominated_starts=len({key(r) for r in rows}),
                distinct_history_groups=len({(r["room"],r["requested_id"],r["common_arrival"],r["retained_original_detector_bit"]) for r in rows}),
                original_environment_sha256=digest(a.repo/"ActiveVisualObjectSearch.py"),source_details_sha256=digest(a.details),rows=rows)
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","traces","details","reference","out"):p.add_argument(k,type=Path)
    investigate(p.parse_args())
