"""Group identical retained sensorimotor windows and score hidden historical labels afterward."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from scipy.io import loadmat
import numpy as np

WINDOWS=(1,2,4,8,16)
ACT=(None,'forward','backward','left','right','rotate_ccw','rotate_cw')


def official_counts(repo,room,target):
    tree=ast.parse((repo/'config.py').read_text())
    var=next(n for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='instance_names')
    codes=ast.literal_eval(var.value)
    counts=Counter()
    for flavor in ('exploration','approaching'):
        with (repo/'test_setups'/(flavor+'_familiar_objects_unfamiliar_scenes')).open() as src:
            for s,name,start in csv.reader(src):
                if s==room and codes[name]==target:counts[start]+=1
    return counts


def equal_key(row,k,full):
    frames=tuple(item[0] for item in row[1:k+1])
    commands=tuple(item[1] for item in row[1:k])
    return (frames,commands,row[0][1] if full else -1)


def add(count,unit,fields,weight=1):
    for key in fields:count[unit+'/'+key]+=weight


def process(room,target,case,k,full,annotations,poses,official,witnesses):
    names=case['names'];routes=case['routes'];count=Counter()
    groups=defaultdict(list);oldbit=case['previous_target_slot_present'];hashes=case['observation_tensor_sha256']
    for old,row in enumerate(routes):
        jobs=official[names[old]]
        if row[0][1]==0:status='first_proposal'
        elif row[0][2]==old:status='first_no_displacement'
        elif len(row)<=k:status='stopped_in_retained_window'
        else:status='eligible'
        add(count,'origins',('assigned',status));add(count,'official_jobs',('assigned',status),jobs)
        if status=='eligible':groups[(oldbit[old],*equal_key(row,k,full))].append(old)
    seen_foregrounds=[any(int(bb[4])==target for bb in annotations[n]['bounding_boxes']) for n in names]
    for (priorbit,frames,commands,incoming),origins in groups.items():
        current=frames[-1];weight=sum(official[names[o]] for o in origins)
        fields=['eligible_groups']
        origins_hash={hashes[o] for o in origins}
        if len(origins)==1:fields.append('single')
        else:
            assert len(origins_hash)>1
            fields.append('multiple')
            visibility={seen_foregrounds[o] for o in origins}
            outputs={routes[o][k][2] for o in origins}
            issued={routes[o][k][1] for o in origins}
            unanimous=len(outputs)==1;opposite=len(visibility)>1
            fields+=['multiple_common' if unanimous else 'multiple_divergent']
            vals=['opposite_visibility' if opposite else 'same_visibility']
            if opposite:
                vals+=['opposite_common' if unanimous else 'opposite_divergent']
            singleton=next(iter(outputs)) if unanimous else None
            if unanimous:
                if singleton==-1:kind='proposal'
                elif singleton==current:kind='stay'
                else:kind='move'
                if opposite:vals.append('opposite_common_'+kind)
            fields.extend(vals)
            # Original camera cluster IDs distinguish a translation from a rotation at the same source station.
            no_repeat=all(len(set([o,*frames]))==k+1 for o in origins)
            has_translation=any(poses[names[u]].cluster_id!=poses[names[v]].cluster_id for u,v in zip(frames,frames[1:]))
            if no_repeat:
                fields+=['simple/'+v for v in vals]
                if has_translation:fields+=['simple_translated/'+v for v in vals]
            if opposite and unanimous and kind=='move':
                legal={annotations[names[current]][key] for key in ACT[1:] if annotations[names[current]][key]}
                assert names[singleton] in legal
                strict=no_repeat and all(singleton not in (o,*frames) for o in origins) and len(legal)>1
                fields+=['opposite_move_unforced'] if len(legal)>1 else []
                if strict:
                    fields.append('simple/opposite_unvisited_unforced_move')
                    has_new_position=poses[names[current]].cluster_id!=poses[names[singleton]].cluster_id
                    if has_translation:fields.append('simple_translated/opposite_unvisited_unforced_move')
                    if has_translation and has_new_position:
                        fields.append('simple_translated/opposite_unvisited_unforced_translation')
                    if not full:
                        example={'room':room,'target':target,'K':k,'present_bit':priorbit,'origins':[names[o] for o in origins],
                                 'prior_visibility':[seen_foregrounds[o] for o in origins],'initial_commands':[ACT[routes[o][0][1]] for o in origins],
                                 'retained_frames':[names[f] for f in frames],'retained_commands':[ACT[i] for i in commands],
                                 'next_commands':sorted(ACT[i] for i in issued),'next_view':names[singleton],
                                 'has_official_start':bool(weight),'alternative_successors':len(legal),
                                 'translation_within_window':has_translation,'next_move_translates':has_new_position}
                        witnesses.append(example)
        add(count,'groups',fields)
        add(count,'origins',fields,len(origins))
        add(count,'official_jobs',fields,weight)
    return count


def main(a):
    registry=json.loads(gzip.decompress(a.traces.read_bytes()));summary=defaultdict(Counter);by_scene={};witnesses=[]
    for key,cases in registry.items():
        room,target=key.split('/');target=int(target)
        native=json.loads((a.data/room/'annotations_new.json').read_bytes())
        official=official_counts(a.repo,room,target)
        mat=loadmat(a.poses/room/'image_structs.mat',squeeze_me=True,struct_as_record=False)
        pose={s.image_name:s for s in mat['image_structs']}
        for k in WINDOWS:
            for mode,full in [('window',False),('all_commands',True)]:
                cell=process(room,target,cases,k,full,native,pose,official,witnesses)
                where=f'{k}/{mode}';summary[where].update(cell)
                by_scene[key+'/'+where]=cell
    record=dict(sealed_routes_sha256=sha256(a.traces.read_bytes()).hexdigest(),summary=summary,stratified=by_scene)
    a.out.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    a.witnesses.write_text(json.dumps(witnesses,sort_keys=True,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('traces','data','poses','repo','out','witnesses'):p.add_argument(n,type=Path)
    main(p.parse_args())
