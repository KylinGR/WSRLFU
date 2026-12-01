"""Check both endpoint conventions against original, unmodified native environment dynamics."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys
import subprocess


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check(a):
    assert subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()=='86f684643cab23337d3aca5deb6e164fae52c63b'
    sys.path.insert(0,str(a.repo))
    original=importlib.import_module('ActiveVisualObjectSearch')
    controller=(a.repo/'RL_agent.py').read_text()
    assert 'if not terminal and action[2] == 1:' in controller
    mappings=((0,0,1),(1,0,0),(2,0,0),(3,0,0),(4,0,0),(0,1,0),(0,2,0))
    scores=read(a.details)
    trace=read(a.trace)
    checked=Counter()
    for rule,rows in scores.items():
        index={(r['suite'],r['idx']):r for r in rows}
        for group,case in trace.items():
            room,label=group.split('/');target=int(label)
            annotations=json.loads((a.data/room/'annotations_new.json').read_bytes())
            assert target not in sum([original.nature_valley,original.soap,original.honey_bunches],[])
            for suite,idx,origin in case['official']:
                expected=index[suite,idx]
                env=original.ActiveVisualObjectSearchEnv()
                env.ids=[target];env.target_object_idx=target-1;env.target_object_id=target
                env.cur_image_name=case['names'][origin]
                env.annotations=annotations
                env.object_proposal_detector='faster_rcnn'
                env.set_of_visited_poses={env.cur_image_name}
                env.nof_steps=0;env.done=False;env.pred_boundary_box=None
                # Native observation generation and statistics files are unnecessary when reconciling sealed policy actions.
                env.create_observation=lambda:None
                env.write_out_statistics=lambda:None
                wins=wrongs=0
                for current,action,next_frame in case['paths'][str(origin)]:
                    assert env.cur_image_name==case['names'][current]
                    _,_,done,info=env.step(mappings[action])
                    assert env.cur_image_name==case['names'][next_frame if next_frame>=0 else current]
                    checked[rule+'_native_steps']+=1
                    if action==0:
                        wins+=int(info['success']);wrongs+=int(not info['success'])
                    if done or (rule=='published_driver' and action==0):break
                assert env.nof_steps==expected['steps'] and wins==int(expected['stop']=='success') and wrongs==expected['wrong_proposals']
                checked[rule+'_native_jobs']+=1;checked[rule+'_native_successes']+=wins
    result={'checked':checked,'unmodified_environment_source_sha256':hashlib.sha256((a.repo/'ActiveVisualObjectSearch.py').read_bytes()).hexdigest(),
            'unmodified_driver_source_sha256':hashlib.sha256((a.repo/'RL_agent.py').read_bytes()).hexdigest()}
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','data','trace','details','out'):p.add_argument(n,type=Path)
    check(p.parse_args())
