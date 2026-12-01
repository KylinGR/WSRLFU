"""Run the same native-weight policy on every legal start of the 13 official transfer combinations."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'avd_recurrent_history'))
GROUPS=('exploration','approaching')
BASE='86f684643cab23337d3aca5deb6e164fae52c63b'


def catalog(repo):
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==BASE
    assert not subprocess.check_output(['git','-C',repo,'status','--porcelain','--','config.py','test_setups','RL_agent.py','ActiveVisualObjectSearch.py'])
    tree=ast.parse((repo/'config.py').read_text())
    values={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in ('instance_names','nature_valley','soap','honey_bunches','config')}
    names=values['instance_names'];cohorts=defaultdict(list)
    for suite in GROUPS:
        with (repo/'test_setups'/(suite+'_unfamiliar_objects_familiar_scenes')).open() as stream:
            for idx,(room,target,frame) in enumerate(csv.reader(stream)):
                assert target not in values['config']['train_object_list']
                cohorts[(room,names[target])].append((suite,idx,frame))
    assert len(cohorts)==13 and sum(map(len,cohorts.values()))==1930
    return cohorts,values


def collect(a):
    import torch
    from policy import World,RecurrentPolicy
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    actor=RecurrentPolicy(a.weights,device=a.device)
    data={};jobs,_=catalog(a.repo)
    with torch.inference_mode():
        for (room,target),cohort in sorted(jobs.items()):
            key=f'{room}-{target}'
            world=World(a.data,room,target,a.device);enc=actor.encode(world);legal=world.features[-1]
            obs=[v.cpu().numpy() for v in world.features]
            feature_sha=[hashlib.sha256(b''.join(v[i].tobytes() for v in obs)).hexdigest() for i in range(len(world.names))]
            routes=np.full((len(world.names),125),-1,dtype=np.int8)
            for i in range(0,len(world.names),128):
                current=np.arange(i,min(i+128,len(world.names)));origins=current.copy();state=None
                for t in range(125):
                    scores,state=actor.step(enc[current],legal[current],state)
                    act=scores.argmax(1).cpu().numpy();routes[origins,t]=act
                    active=act!=0
                    if not np.any(active):break
                    current=world.successors[current[active],act[active]]
                    origins=origins[active]
                    state=[(c[active],h[active]) for c,h in state]
            np.save(out/(key+'.npy'),routes,allow_pickle=False)
            data[key]=dict(room=room,target=target,names=world.names,initial_proposal_available=world.present,
                           observation_sha256=feature_sha,action_table_sha256=hashlib.sha256(routes.tobytes()).hexdigest())
            print(key,len(world.names),len(cohort),int((routes>=0).sum()),flush=True)
    (out/'index.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','data','weights','out'):p.add_argument(k,type=Path)
    p.add_argument('--device',default='cuda');collect(p.parse_args())
