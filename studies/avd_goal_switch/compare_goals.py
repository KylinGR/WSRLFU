"""Match alternative newly requested targets on the very same uncertain physical past."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json
from score_switch import load,physical,correct


def run(a):
    data=load(a.seal);registry={};by=defaultdict(dict);stats=Counter();class_stats=Counter();example=None;stronger=None
    for key,cell in sorted(data["cells"].items()):
        room,prev,new=key.split("/");old=int(prev);new=int(new)
        if room not in registry:registry[room]=json.loads((a.data/room/"annotations_new.json").read_bytes())
        ref=data["original"][room+"/"+prev];names=ref["names"]
        for g in cell["groups"]:
            origins=tuple(g["origins"]);label=(room,old,origins)
            old_tapes=[ref["paths"][str(o)][1:] for o in origins]
            past=[any(b[4]==old for b in registry[room][names[o]]["bounding_boxes"]) for o in origins]
            common_old=len({physical(v) for v in old_tapes})==1
            p=[cell["carry"][str(o)] for o in origins];first=[v[0][2] for v in p]
            same_first=len(set(first))==1;full=len({physical(v) for v in p})==1
            def result(v):
                if v[-1][1]!=0:return "open"
                return "correct" if correct(registry[room][names[v[-1][0]]],new,{new}) else "wrong"
            correctness=[result(v) for v in p];always=full and set(correctness)=={"correct"}
            mixed="correct" in correctness and len(set(correctness))>1
            tags=dict(old_whole_common=common_old,old_whole_common_then_new_first_divergence=common_old and not same_first,
                      old_whole_common_then_new_mixed_success=common_old and mixed,
                      old_whole_common_then_new_first_divergence_and_mixed_success=common_old and not same_first and mixed,
                      old_whole_common_then_new_first_divergence_and_mixed_success_with_opposite_annotation=common_old and not same_first and mixed and len(set(past))>1)
            for k,v in tags.items():class_stats[k]+=v;stats[k]+=len(g["jobs"])*v
            item=dict(old_target=old,new_target=new,common_arrival=p[0][0][0],origins=origins,old_annotation=past,
                      first=first,outcomes=correctness,lengths=[len(v) for v in p],whole_agrees=full,
                      all_correct=always,old_whole_agrees=common_old,room=room)
            if tags["old_whole_common_then_new_first_divergence_and_mixed_success_with_opposite_annotation"] and stronger is None:stronger=item
            by[label][new]=(item,g["jobs"])
    for _,targets in sorted(by.items()):
        for i,j in combinations(sorted(targets),2):
            (u,jobs),(v,dup)=targets[i],targets[j];assert jobs==dup
            cu=len(set(u["first"]))==1;cv=len(set(v["first"]))==1
            first_split=cu!=cv
            one_correct=(u["all_correct"] and not cv) or (v["all_correct"] and not cu)
            opposite=len(set(u["old_annotation"]))==2
            for k,b in dict(available_goal_pairs=True,only_one_new_goal_preserves_next=first_split,
                    one_common_exact_success_and_other_next_divergent=one_correct,
                    opposite_old_annotation_and_one_common_exact_success_and_other_next_divergent=opposite and one_correct).items():
                class_stats[k]+=b;stats[k]+=b*len(jobs)
            if one_correct and (example is None or (opposite and len(set(example["a"]["old_annotation"]))<2)):
                example=dict(a=u,b=v,first_source_ticket=jobs[0])
    summary=dict(cohort=data["cohort"],job_goal_counts=stats,distinct_class_goal_counts=class_stats,
                  scope_comparison=example,previous_whole_agreement_counterexample=stronger)
    a.out.write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","seal","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
