"""Minimal exact alphabets for the published controller's future commands on a finite catalog."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,json,math
import numpy as np
import torch
from policy import World,RecurrentPolicy
from replay import ROOMS

def measures(groups):
    den=sum(len(x) for x in groups.values());bits=fixed=zero=single=0
    for vals in groups.values():
        counts=Counter(vals);n=len(vals);k=len(counts)
        bits+=sum(f*math.log2(n/f) for f in counts.values())
        fixed+=n*(k-1).bit_length();zero+=n*(k==1);single+=k==1
    return dict(histories=den,groups=len(groups),no_detail_groups=single,no_detail_histories=zero,conditional_bits=bits/den,mean_fixed_length_bits=fixed/den)

def run(a):
    net=RecurrentPolicy(a.weights)
    indices=defaultdict(lambda:defaultdict(list));private=[]
    with torch.inference_mode():
        for room,targets in ROOMS.items():
            for t in targets:
                w=World(a.data,room,t,net.device);en=net.encode(w);allowed=w.features[-1];start_q,history=net.step(en,allowed)
                first=start_q.argmax(1).cpu().tolist()
                group=defaultdict(list)
                for i,k in enumerate(first):
                    j=int(w.successors[i,k])
                    if k and j!=i:group[(j,w.present[i])].append(i)
                starts=[];pos=[];keys=[]
                for k,ss in group.items():
                    if len(ss)<2:continue
                    for i in ss:
                        starts.append(i);pos.append(k[0]);keys.append((room,t,*k))
                history=[(c[starts],h[starts]) for c,h in history]
                outputs=[[] for _ in starts];alive=list(range(len(starts)))
                for step in range(12):
                    if not alive:break
                    ix=[pos[i] for i in alive]
                    q,nxt=net.step(en[ix],allowed[ix],[(c[alive],h[alive]) for c,h in history])
                    for (c,h),(nc,nh) in zip(history,nxt):c[alive],h[alive]=nc,nh
                    left=[]
                    for i,action in zip(alive,q.argmax(1).cpu().tolist()):
                        j=pos[i]
                        if action==0: outputs[i].append(('sign',j,w.boxes[j]));continue
                        dest=int(w.successors[j,action])
                        outputs[i].append(('move',dest));pos[i]=dest;left.append(i)
                    alive=left
                for i,k in enumerate(keys):
                    src=starts[i];name=w.names[src];r=w.rows[name]
                    visible=any(int(box[4])==t for box in r['bounding_boxes'])
                    indices['prior_source'][k].append(src);indices['prior_target_visibility'][k].append(visible)
                    for h in [1,2,3,5,8,12]:
                        prefix=tuple(outputs[i][:h])
                        indices[f'commands/{h}'][k].append(prefix)
                        indices[f'commands_and_prior_visibility/{h}'][k].append((prefix,visible))
                    private.append([k,name,visible,outputs[i]])
    summary={key:measures(value) for key,value in indices.items()}
    a.out.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    a.private.write_text(json.dumps(private,separators=(',',':'))+'\n')
if __name__=='__main__':
    args=argparse.ArgumentParser()
    for k in ('data','weights','out','private'):args.add_argument(k,type=Path)
    run(args.parse_args())
