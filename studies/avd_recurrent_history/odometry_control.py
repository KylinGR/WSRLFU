from pathlib import Path
import argparse,json
from collections import Counter,defaultdict
from semantics import ACTIONS

def analyze(args):
    # The two-step Q vectors were sealed before using any author annotations.
    runs=json.loads(args.rows.read_bytes()); totals=defaultdict(Counter)
    for key,rows in runs.items():
        room,t=key.split('/');t=int(t)
        scene=json.loads((args.data/room/'annotations_new.json').read_bytes());groups=defaultdict(lambda:defaultdict(list))
        for past,now,q1,q2 in rows:
            act=max(range(7),key=q1.__getitem__)
            if not act or scene[past][ACTIONS[act]]!=now:continue
            k=max(range(7),key=q2.__getitem__);next_move=('sign',now) if not k else ('move',scene[now][ACTIONS[k]] or now)
            raw=scene[past].get('faster_rcnn_proposals')
            proposed=raw is not None and raw[2][t-1]>0
            visible=any(int(z[4])==t for z in scene[past]['bounding_boxes'])
            for label,value in [('no_old_direction',None),('rotation_or_translation',act>=5),('full_direction',act)]:
                groups[label][(now,proposed,value)].append((next_move,visible))
        for label,gr in groups.items():
            c=totals[label]
            for (now,prop,v),items in gr.items():
                c['all_groups']+=1;c['histories']+=len(items)
                if len(items)<2:continue
                c['older_view_unresolved']+=1
                b={x for x,y in items};visibility_mixed=len({y for x,y in items})>1
                c['common_action']+=len(b)==1
                c['unknown_target_visibility']+=visibility_mixed
                c['common_nonself_motion_with_unknown_prior_visibility']+=(len(b)==1 and next(iter(b))[0]=='move' and next(iter(b))[1]!=now and visibility_mixed)
    args.out.write_text(json.dumps(totals,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','rows','out'):p.add_argument(k,type=Path)
    analyze(p.parse_args())
