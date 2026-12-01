"""Independent source-label evaluator run after sealing complete scalar Q outputs."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
ACTIONS=(None,'forward','backward','left','right','rotate_ccw','rotate_cw')
def run(a):
    inputs=json.loads(a.rows.read_bytes());slices={};total=defaultdict(Counter);examples=defaultdict(list)
    for key,rows in inputs.items():
        scene,obj=key.split('/');target=int(obj)
        entries=json.loads((a.data/scene/'annotations_new.json').read_bytes())
        def present(frame):
            reg=entries[frame].get('faster_rcnn_proposals');return bool(reg is not None and reg[2][target-1]>0)
        def command(frame,q):
            act=max(range(7),key=q.__getitem__)
            if act==0:
                reg=entries[frame].get('faster_rcnn_proposals')
                box=tuple(int(reg[k][target-1]) for k in range(4,8)) if reg else ()
                return ('sign',box)
            return ('move',entries[frame][ACTIONS[act]] or frame)
        groups=defaultdict(lambda:defaultdict(list))
        for prior,arrival,q1,q2 in rows:
            grouping=(arrival,present(prior));act=command(arrival,q2)
            groups['scheduled'][grouping].append((prior,act))
            if command(prior,q1)==('move',arrival):
                groups['policy_reachable'][grouping].append((prior,act))
        for mode,cohort in groups.items():
            c=Counter()
            for (frame,p),alternatives in cohort.items():
                if len(alternatives)<2:continue
                distinct={act for _,act in alternatives}
                seen=[]
                for n,_ in alternatives:
                    seen.append(tuple(sorted({int(z[4]) for z in entries[n]['bounding_boxes']})))
                loc={target in labels for labels in seen};general=len(set(seen))>1
                c['ambiguous_groups']+=1
                c['opposite_target_visibility']+=len(loc)>1
                c['different_annotated_names']+=general
                if len(distinct)>1:continue
                c['common_action']+=1;c['common_action_known_prior_target_visibility']+=len(loc)==1
                c['common_action_unknown_prior_target_visibility']+=len(loc)>1
                op,where=next(iter(distinct))
                if op!='move' or where==frame:continue
                c['common_movement']+=1
                c['common_movement_different_named_set']+=general
                if len(loc)>1:
                    c['common_movement_opposite_target_visibility']+=1
                    c['native_pasts_in_these_groups']+=len(alternatives)
                    couple=[]
                    for yes in [True,False]:
                        k=next(i for i,z in enumerate(seen) if (target in z)==yes)
                        name=alternatives[k][0]
                        f=a.data/scene/'bottleneck'/(name[:-4]+'.npy')
                        couple.append(dict(frame=name,visibility=yes,archive_feature_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),source_boxes=[z for z in entries[name]['bounding_boxes'] if int(z[4])==target]))
                    examples[mode].append(dict(room=scene,target=target,current_frame=frame,prior_detector_bit=p,same_successor=where,legal_successors=len({entries[frame][v] for v in ACTIONS[1:] if entries[frame][v]}),candidate_source_count=len(alternatives),records=couple))
            slices[key+'/'+mode]=c;total[mode].update(c)
    a.output.write_text(json.dumps(dict(by_room_target=slices,summary=total,rows_sha256=hashlib.sha256(a.rows.read_bytes()).hexdigest()),indent=2,sort_keys=True)+'\n')
    a.examples.write_text(json.dumps(examples,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','rows','output','examples'):p.add_argument(k,type=Path)
    run(p.parse_args())
