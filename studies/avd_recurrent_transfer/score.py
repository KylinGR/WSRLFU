"""Score sealed official transfer jobs and all genuinely reached incoming histories."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect import catalog

ACTIONS=(None,'forward','backward','left','right','rotate_ccw','rotate_cw')


def correct(row,target,accepted):
    reg=row.get('faster_rcnn_proposals')
    if not reg:return False
    box=[int(reg[j][target-1]*600/1920) for j in range(4,8)]
    x,y,X,Y=box
    if x<0 or y<0 or X>600 or Y>338 or x>=X or y>=Y:return False
    for original in row['bounding_boxes']:
        if original[4] not in accepted:continue
        l,t,r,b=[int(c*600/1920) for c in original[:4]]
        overlap=max(0,min(X,r)-max(x,l))*max(0,min(Y,b)-max(y,t))
        area=(r-l)*(b-t)+(X-x)*(Y-y)-overlap
        if area>0 and overlap/area>.3:return True
    return False


def tapes(world,raw,native):
    names=world['names'];ids={n:i for i,n in enumerate(names)}
    edges=np.asarray([[-1,*[ids.get(native[n][a],i) for a in ACTIONS[1:]]] for i,n in enumerate(names)])
    physical=[]
    for old,line in enumerate(raw):
        cur=old;route=[]
        for code in line:
            if code<0:break
            nxt=int(edges[cur,code]);route.append(nxt)
            if nxt<0:break
            cur=nxt
        physical.append(route)
    return edges,physical


def freeze_trace(physical,old,hor):
    r=physical[old][:hor]
    # A proposal at time zero has the start as current view.
    if r[-1]==-1:return r, (r[-2] if len(r)>1 else old)
    return r,None


def score(a):
    cohorts,conf=catalog(a.repo)
    data=json.loads((a.traces/'index.json').read_bytes());out=defaultdict(Counter);details=[];actions={}
    for (room,target),jobs in sorted(cohorts.items()):
        key=f'{room}-{target}';reg=data[key];names=reg['names'];idx={n:i for i,n in enumerate(names)}
        native=json.loads((a.data/room/'annotations_new.json').read_bytes());assert set(names)==set(native)
        arr=np.load(a.traces/(key+'.npy'),allow_pickle=False);assert sha256(arr.tobytes()).hexdigest()==reg['action_table_sha256']
        accepted=next((set(conf[group]) for group in ('nature_valley','soap','honey_bunches') if target in conf[group]),{target})
        strict=[correct(native[n],target,{target}) for n in names];driver=[correct(native[n],target,accepted) for n in names]
        visible=[any(b[4]==target for b in native[n]['bounding_boxes']) for n in names]
        edges,physical=tapes(reg,arr,native);actions[key]=int((arr>=0).sum())
        for control in ('bit','bit_and_command'):
            grouped=defaultdict(list);oldto={}
            globals_=Counter()
            for old,line in enumerate(physical):
                if line[0]==-1:first='initial_proposal'
                elif line[0]==old:first='initial_stay'
                else:first='eligible'
                globals_[first]+=1;globals_['origins']+=1
                if first!='eligible':continue
                grouping=(line[0],reg['initial_proposal_available'][old], int(arr[old,0]) if control=='bit_and_command' else -1)
                grouped[grouping].append(old);oldto[old]=grouping
            for (cur,bit,direction),pool in grouped.items():
                globals_['groups']+=1
                if len(pool)<2:continue
                assert len({reg['observation_sha256'][old] for old in pool})>1
                globals_['multiple_groups']+=1
                choices={physical[o][1] for o in pool};opposite=len({visible[o] for o in pool})==2
                common=len(choices)==1
                globals_['common_operation']+=common;globals_['opposite_visibility']+=opposite
                globals_['opposite_common']+=opposite and common;globals_['opposite_divergent']+=opposite and not common
                if not common:continue
                dest=next(iter(choices))
                globals_['common_actual_move']+=dest>=0 and dest!=cur
                if opposite and dest>=0 and dest!=cur:
                    globals_['opposite_common_move']+=1
                    possible=set(edges[cur,1:])-{cur}
                    globals_['opposite_common_unvisited_unforced_move']+=(dest not in pool and len(possible)>=2)
            for axis in ('all',room,'id'+str(target),key):out[f'starts/{control}/{axis}'].update(globals_)
            for suite,ii,name in jobs:
                old=idx[name];pool=grouped[oldto[old]] if old in oldto else []
                opposing=len({visible[o] for o in pool})>1
                for horizon in (120,125):
                    r,frame=freeze_trace(physical,old,horizon)
                    ok=frame is not None and driver[frame];exact=frame is not None and strict[frame]
                    c=Counter(assigned=1,steps=len(r),native_success=int(ok),exact_target_success=int(exact),alias_only_success=int(ok and not exact),
                              proposed=int(frame is not None),wrong_proposal=int(frame is not None and not ok),deadline=int(frame is None))
                    if not pool:c['initial_proposal' if r[0]==-1 else 'initial_stay']+=1
                    elif len(pool)==1:
                        c['single_origin']+=1;c['identified_native_success']+=ok;c['identified_exact_success']+=exact
                    else:
                        c['multiple_origins']+=1;c['multiple_native_success']+=ok;c['multiple_exact_success']+=exact
                        delay=next((s-1 for s in range(1,len(r)) if len({physical[o][s] for o in pool})>1),len(r)-1)
                        # All candidate runs have at least s+1 entries until the first different physical action.
                        c['first_is_common']+=delay>0;c['first_diverges']+=delay==0
                        c['two_common_actions']+=delay>=2;c['common_actions_total']+=delay
                        c['first_common_actual_move']+=delay>0 and r[1]>=0 and r[1]!=r[0]
                        c['never_recover']+=delay==len(r)-1
                        c['native_success_without_recovery']+=ok and delay==len(r)-1
                        c['exact_success_without_recovery']+=exact and delay==len(r)-1
                        c['opposite_visibility']+=opposing
                        c['opposite_visibility_common_next']+=opposing and delay>0
                        c['opposite_visibility_divergent_next']+=opposing and delay==0
                        c['opposite_visibility_common_move']+=opposing and delay>0 and r[1]>=0 and r[1]!=r[0]
                        c['opposite_exact_success_without_recovery']+=opposing and exact and delay==len(r)-1
                    for axis in ('all',room,'id'+str(target),key,suite):out[f'jobs/{horizon}/{control}/{axis}'].update(c)
                    if control=='bit' and horizon==125:details.append(dict(room=room,target=target,idx=ii,suite=suite,old=old,n=len(r),native=ok,exact=exact,terminal=frame))
    assert out['jobs/125/bit/all']['assigned']==1930
    result=dict(cells=out,native_source_decisions_by_room_target=actions,table_sha256={k:v['action_table_sha256'] for k,v in data.items()})
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    a.details.write_bytes(gzip.compress(json.dumps(details,sort_keys=True,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','data','traces','out','details'):p.add_argument(n,type=Path)
    score(p.parse_args())
