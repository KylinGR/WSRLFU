"""Adjudicate target switches only after the actor has sealed its new-target paths."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"avd_recurrent_transfer"))
from score import correct

def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def physical(p):return tuple(x[2] for x in p)

def score(a):
    archive=load(a.seal);totals=defaultdict(Counter);groupstats=defaultdict(Counter);samples={}
    ss=Counter()
    for d in archive["screen"].values():ss.update(d)
    seen=set();trans=defaultdict(Counter);table={};sources={}
    for cell,data in sorted(archive["cells"].items()):
        room,old,new=cell.split("/");old=int(old);new=int(new)
        if room not in sources:sources[room]=json.loads((a.data/room/"annotations_new.json").read_bytes())
        annotations=sources[room]
        entry=archive["original"][f"{room}/{old}"];names=entry["names"]
        scopes=("all",room,"new/"+str(new),cell)
        def outcome(p):
            if p[-1][1]:
                assert len(p)==124
                return "open"
            return "correct" if correct(annotations[names[p[-1][0]]],new,{new}) else "wrong"
        for record in data["groups"]:
            origins=record["origins"]
            present=[any(b[4]==old for b in annotations[names[o]]["bounding_boxes"]) for o in origins]
            opp=len(set(present))==2
            oldpaths={o:entry["paths"][str(o)][1:] for o in origins}
            oldfull=len({physical(t) for t in oldpaths.values()})==1
            osp=next(iter(oldpaths.values()))
            arrival=osp[0][0];oldnext=osp[0][2];oldreal=oldnext not in (-1,arrival)
            assert all(t[0][2]==oldnext and t[0][0]==arrival for t in oldpaths.values())
            carry={o:data["carry"][str(o)] for o in origins};reset=data["reset"][str(arrival)]
            assert all(t[0][0]==arrival for t in carry.values()) and reset[0][0]==arrival
            outcomes={o:outcome(t) for o,t in carry.items()};reset_result=outcome(reset)
            chosen={t[0][2] for t in carry.values()}
            newcommon=len(chosen)==1;newfull=len({physical(t) for t in carry.values()})==1
            common_prefix=0
            for steps in zip(*carry.values()):
                if len({s[2] for s in steps})!=1:break
                common_prefix+=1
            flag={"groups":1,"opposite_old_annotation":opp,"old_common_next_physical_move":oldreal,
                  "old_whole_common":oldfull,"new_first_common":newcommon,"new_first_diverges":not newcommon,
                  "new_whole_common":newfull,"new_first_common_later_diverges":newcommon and not newfull,
                  "lost_whole_agreement":oldfull and not newfull,"gained_whole_agreement":not oldfull and newfull,
                  "old_and_new_whole_common":oldfull and newfull,"some_origin_correct":'correct' in outcomes.values(),
                  "all_origins_correct":set(outcomes.values())=={'correct'},
                  "new_whole_common_correct":newfull and set(outcomes.values())=={'correct'},
                  "new_whole_common_wrong":newfull and set(outcomes.values())=={'wrong'},
                  "new_whole_common_open":newfull and set(outcomes.values())=={'open'},
                  "exact_success_changes_with_old_origin":0<len([v for v in outcomes.values() if v=='correct'])<len(origins),
                  "opposite_with_common_new_correct_suffix":opp and newfull and set(outcomes.values())=={'correct'},
                  "opposite_with_new_first_divergence":opp and not newcommon,
                  "opposite_with_new_full_divergence":opp and not newfull,
                  "all_origins_same_sign_or_deadline_category":len(set(outcomes.values()))==1,
                  "opposite_with_mixed_strict_success":opp and 'correct' in outcomes.values() and len(set(outcomes.values()))>1}
            for s in scopes:groupstats[s].update(flag)
            for suite,j,o in record["jobs"]:
                assert o in origins
                ca=carry[o];pr=oldpaths[o];caout=outcomes[o]
                job={"switch_dispatches":1,"actual_carry_"+caout:1,"actual_reset_"+reset_result:1,
                     "carry_suffix_actions":len(ca),"reset_suffix_actions":len(reset),
                     "reset_gains_success":reset_result=='correct' and caout!='correct',
                     "reset_loses_success":reset_result!='correct' and caout=='correct',
                     "carry_first_vs_reset_differs":ca[0][2]!=reset[0][2],
                     "carry_whole_vs_reset_differs":physical(ca)!=physical(reset),
                     "new_carry_changes_first_vs_old":ca[0][2]!=pr[0][2],
                     "new_carry_changes_whole_vs_old":physical(ca)!=physical(pr),
                     "actual_carry_correct_while_immediate_recovery_unneeded":caout=='correct' and newcommon,
                     "actual_carry_correct_while_whole_recovery_unneeded":caout=='correct' and newfull,
                     "actual_carry_correct_while_immediate_recovery_needed":caout=='correct' and not newcommon,
                     "first_common_action_count":common_prefix}
                for name in (*scopes,suite,"old_next_is_distinct_move" if oldreal else "old_next_is_sign_or_stay"):
                    totals[name].update(job);totals[name].update({k:v for k,v in flag.items() if k!="groups"})
                    trans[name][caout+"_to_"+reset_result]+=1
                unique=(room,old,new,o)
                if unique not in seen:
                    seen.add(unique)
                    totals["deduplicated_switch_starts"].update(job)
                    totals["deduplicated_switch_starts"].update({k:v for k,v in flag.items() if k!="groups"})
                    trans["deduplicated_switch_starts"][caout+"_to_"+reset_result]+=1
                tags=[k for k in ("new_whole_common_correct","new_whole_common_wrong","new_whole_common_open",
                      "opposite_with_common_new_correct_suffix","opposite_with_new_first_divergence",
                      "opposite_with_mixed_strict_success","exact_success_changes_with_old_origin") if flag[k]]
                if caout=="correct" and not newcommon:tags.append("actual_success_with_immediate_divergence")
                if reset_result=="correct" and caout!="correct":tags.append("reset_repairs")
                if reset_result!="correct" and caout=="correct":tags.append("reset_loses")
                for tag in tags:
                    if tag in samples:continue
                    samples[tag]=dict(room=room,old_target=old,new_target=new,suite=suite,index=j,
                         actual_origin=o,origins=origins,old_annotations=present,arrival=arrival,old_first=oldnext,
                         carry_first={o:t[0][2] for o,t in carry.items()},outcomes=outcomes,reset_outcome=reset_result,
                         carry_suffix_lengths={o:len(t) for o,t in carry.items()},reset_length=len(reset),
                         old_and_new_motions_match_after_switch=physical(pr)==physical(ca),prefix=common_prefix)
    assert ss['offered']==(600 if archive['cohort']=='familiar' else 1930)
    for s,c in totals.items():
        n=c['switch_dispatches']
        assert c['new_first_common']+c['new_first_diverges']==n
        assert c['new_whole_common_correct']+c['new_whole_common_wrong']+c['new_whole_common_open']==c['new_whole_common']
    a.out.write_text(json.dumps(dict(cohort=archive['cohort'],screen=ss,source_sha256=sha256(a.seal.read_bytes()).hexdigest(),
                    metrics=totals,distinct_class_by_new_goal=groupstats,carry_to_reset=trans,examples=samples),
                    sort_keys=True,indent=2)+'\n')

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("data","seal","out"):p.add_argument(f,type=Path)
    score(p.parse_args())
