"""Evaluate the exact proposal-or-movement consumer along common DRQN continuations."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json
import numpy as np
import torch
from policy import World,RecurrentPolicy
from replay import ROOMS

def run(a):
    net=RecurrentPolicy(a.weights);cells={};totals=Counter();groups=[]
    with torch.inference_mode():
        for room,targets in ROOMS.items():
            for target in targets:
                w=World(a.data,room,target,net.device);x=net.encode(w);m=w.features[-1]
                q,prior_state=net.step(x,m);act=q.argmax(1).cpu().tolist();sources=defaultdict(list)
                for i,k in enumerate(act):
                    nxt=int(w.successors[i,k])
                    if k and nxt!=i:sources[(nxt,w.present[i])].append(i)
                active=[(j,b,ss) for (j,b),ss in sorted(sources.items()) if len(ss)>1]
                counters=Counter();index=[];starts=[]
                for g,(j,b,ss) in enumerate(active):
                    for i in ss:index.append(g);starts.append(i)
                identities=sorted(set(index));pos=[j for j,b,ss in active];slices={g:np.where(np.asarray(index)==g)[0] for g in identities}
                hist=[(c[starts],h[starts]) for c,h in prior_state]
                records=[dict(room=room,target=target,arrival=w.names[j],sources=[w.names[i] for i in ss],
                              original_detector=b,progress=0,steps=0,outcome='cap',requested_visibility_varies=len({any(int(bb[4])==target for bb in w.rows[w.names[i]]['bounding_boxes']) for i in ss})>1) for j,b,ss in active]
                for step in range(1,a.horizon+1):
                    if not identities:break
                    ids=np.concatenate([slices[g] for g in identities]);frames=[pos[index[i]] for i in ids]
                    q2,new=net.step(x[frames],m[frames],[(c[ids],h[ids]) for c,h in hist])
                    for (c,h),(cn,hn) in zip(hist,new):c[ids],h[ids]=cn,hn
                    commands=q2.argmax(1).cpu().numpy();offset=0;remaining=[]
                    for g in identities:
                        j=pos[g];n=len(slices[g]);vals=commands[offset:offset+n];offset+=n
                        choices={('sign',j) if k==0 else ('move',int(w.successors[j,k])) for k in vals}
                        r=records[g]
                        if len(choices)>1:
                            r['outcome']='refine';r['first_disagreement']=step;continue
                        op,place=next(iter(choices));r['steps']+=1
                        if op=='sign':
                            r['outcome']='proposal';r['last_view']=w.names[j];r['terminal_box']=w.boxes[j];continue
                        r['progress']+=place!=j;pos[g]=place;remaining.append(g)
                    identities=remaining
                for r in records:
                    counters['pairs_or_larger']+=1;counters[r['outcome']]+=1
                    for t in (1,2,3,5,10):
                        counters['at_least_'+str(t)+'_physical_moves']+=r['progress']>=t
                    if r['requested_visibility_varies']:
                        counters['opposite_visibility']+=1
                        counters['opposite_visibility_two_or_more_moves']+=r['progress']>=2
                        counters['opposite_visibility_five_or_more_moves']+=r['progress']>=5
                    if r['outcome']=='proposal' and r['progress']>0:counters['signed_after_continued_motion']+=1
                cells[f'{room}/{target}']=counters;totals.update(counters);groups.extend(records)
                print(room,target,dict(counters),flush=True)
    a.out.write_text(json.dumps(dict(horizon=a.horizon,by_home_target=cells,total=totals),sort_keys=True,indent=2)+'\n')
    a.rows.write_text(json.dumps(groups,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','weights','out','rows'):p.add_argument(k,type=Path)
    p.add_argument('--horizon',type=int,default=12)
    run(p.parse_args())
