"""Enumerate native incoming histories before looking at evaluator labels."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json
import numpy as np
import torch
from policy import RecurrentPolicy,World

ROOMS={'Home_010_1':(5,2),'Home_015_1':(5,25)}

def accumulate(data,rows,world):
    seen=Counter()
    for key,items in rows.items():
        old=[i for i,a in items];actions=[a for i,a in items];cur,visible=key
        n=len(old);seen['groups']+=1;seen['histories']+=n
        if n<2:continue
        seen['ambiguous_previous_groups']+=1;seen['ambiguous_previous_histories']+=n
        physical=[('sign',world.boxes[cur]) if a==0 else ('move',int(world.successors[cur,a])) for a in actions]
        agreed=len(set(physical))==1
        seen['agreement_groups' if agreed else 'disagreement_groups']+=1
        seen['agreement_histories' if agreed else 'disagreement_histories']+=n
        if not agreed:continue
        if physical[0][0]=='move':
            if physical[0][1]==cur:seen['common_no_displacement']+=1
            else:
                seen['common_paid_move']+=1
                legal=set(world.successors[cur,1:])-{cur}
                seen['common_move_multiple_legal']+=len(legal)>1
        elif world.present[cur]:seen['common_nonempty_proposal']+=1
        else:seen['common_empty_proposal_attempt']+=1
    data.update(seen)
    return seen

def run(p):
    actor=RecurrentPolicy(p.weights)
    audit={};groups={};all_counts=defaultdict(Counter)
    with torch.inference_mode():
        for room,targets in ROOMS.items():
            for target in targets:
                world=World(p.data,room,target,actor.device); feats=actor.encode(world);legal=world.features[-1]
                q,states=actor.step(feats,legal);one=q.argmax(1).cpu().numpy()
                sources=[];currents=[]
                for i,edges in enumerate(world.successors):
                    for j in sorted(set(edges[1:])-{i}):
                        sources.append(i);currents.append(j)
                fixed=defaultdict(list);greedy=defaultdict(list);rows=[]
                for start in range(0,len(sources),192):
                    si=np.asarray(sources[start:start+192]);ci=np.asarray(currents[start:start+192])
                    q2,_=actor.step(feats[ci],legal[ci],[(c[si],h[si]) for c,h in states]);q2=q2.cpu().numpy()
                    for i,j,qq in zip(si,ci,q2):
                        a=int(qq.argmax());key=(int(j),world.present[i]);entry=(int(i),a)
                        fixed[key].append(entry)
                        projected=one[i]!=0 and world.successors[i,one[i]]==j
                        if projected:greedy[key].append(entry)
                        rows.append([world.names[i],world.names[j],q[i].cpu().numpy().tolist(),qq.tolist()])
                for mode,rec in [('scheduled',fixed),('policy_reachable',greedy)]:
                    groups[f'{room}/{target}/{mode}']=accumulate(all_counts[mode],rec,world)
                audit[f'{room}/{target}']=rows
                print(room,target,groups[f'{room}/{target}/policy_reachable'],flush=True)
    p.out.mkdir(exist_ok=True,parents=True)
    (p.out/'rows.json').write_text(json.dumps(audit,separators=(',',':'))+'\n')
    (p.out/'results.json').write_text(json.dumps(dict(summary=all_counts,groups=groups),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);run(p.parse_args())
