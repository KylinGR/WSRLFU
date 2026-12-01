"""Post-registered control: additionally retain the first command on the already-sealed source paths."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from score_switch import correct, load, physical


def run(a):
    archive=load(a.seal);annotations={};tot=Counter();unique=Counter();seen=set()
    goalsets=defaultdict(dict);examples={}
    for key,cell in sorted(archive["cells"].items()):
        room,old,new=key.split("/");old=int(old);new=int(new)
        if room not in annotations:annotations[room]=json.loads((a.data/room/"annotations_new.json").read_bytes())
        ref=archive["original"][f"{room}/{old}"];names=ref["names"]
        for g in cell["groups"]:
            bycmd=defaultdict(list)
            for o in g["origins"]:bycmd[ref["paths"][str(o)][0][1]].append(o)
            for suite,idx,o in g["jobs"]:
                tot["original_qualified_switches"]+=1
                first_cmd=ref["paths"][str(o)][0][1];group=tuple(bycmd[first_cmd])
                if len(group)==1:continue
                paths=[cell["carry"][str(i)] for i in group];first={p[0][2] for p in paths}
                full=len({physical(p) for p in paths})==1
                def status(p):
                    if p[-1][1]:return "open"
                    return "correct" if correct(annotations[room][names[p[-1][0]]],new,{new}) else "wrong"
                outcomes=[status(p) for p in paths]
                flags=[any(b[4]==old for b in annotations[room][names[j]]["bounding_boxes"]) for j in group]
                opp=len(set(flags))>1;split=len(first)>1;win=full and set(outcomes)=={"correct"}
                note=dict(remaining_multiple=1,first_diverges=split,whole_common=full,whole_common_strict_success=win,
                     old_annotation_opposite=opp,opposite_and_first_diverges=opp and split,opposite_and_common_success=opp and win,
                     success_varies_by_predecessor="correct" in outcomes and len(set(outcomes))>1)
                tot.update(note);identity=(room,old,new,group)
                if identity not in seen:
                    seen.add(identity);unique.update(note)
                jkey=(room,old,suite,idx,o,group);goalsets[jkey][new]=(split,win,opp)
                if opp and "opposite" not in examples:
                    examples["opposite"]=dict(room=room,old_target=old,new_target=new,suite=suite,index=idx,
                       origins=group,old_command=first_cmd,actual_origin=o,old_annotation=flags,new_first=[p[0][2] for p in paths],outcomes=outcomes)
    from itertools import combinations
    for goals in goalsets.values():
        for (s1,w1,o1),(s2,w2,o2) in combinations(goals.values(),2):
            assert o1==o2
            tot["alternative_goal_pairs"]+=1
            tot["only_one_new_goal_preserves_next"]+=(s1!=s2)
            tot["one_common_exact_success_other_first_diverges"]+=int(w1 and s2 or w2 and s1)
            tot["opposite_and_one_common_exact_success_other_first_diverges"]+=int(o1 and (w1 and s2 or w2 and s1))
    a.out.write_text(json.dumps(dict(cohort=archive["cohort"],posthoc="retaining the measured previous discrete command",
                                   actual_switch_weights=tot,distinct_class_goal_weights=unique,examples=examples),sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("data","seal","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
