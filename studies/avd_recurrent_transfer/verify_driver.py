"""Cross-check every completed official trajectory with the original environment and scorer."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from collect import catalog


def audit(a):
    groups,conf=catalog(a.repo);sys.path.insert(0,str(a.repo))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    refs=json.loads(gzip.decompress(a.details.read_bytes()))
    index=json.loads((a.traces/'index.json').read_bytes())
    if a.second_traces:
        assert (a.second_traces/'index.json').read_bytes()==(a.traces/'index.json').read_bytes()
    verified=Counter()
    for (room,target),jobs in sorted(groups.items()):
        key=f'{room}-{target}';src=a.traces/(key+'.npy')
        if a.second_traces:assert src.read_bytes()==(a.second_traces/src.name).read_bytes()
        by_id={(r['suite'],r['idx']):r for r in refs if r['room']==room and r['target']==target}
        env=ActiveVisualObjectSearchEnv();env.object_proposal_detector='faster_rcnn'
        env.target_object_idx=target-1;env.target_object_id=target
        ids=next((conf[group] for group in ('nature_valley','soap','honey_bunches') if target in conf[group]),[target])
        env.annotations=json.loads((a.data/room/'annotations_new.json').read_bytes())
        env.create_observation=lambda:None;env.write_out_statistics=lambda:None
        names=index[key]['names'];origin={n:i for i,n in enumerate(names)};raw=np.load(src,allow_pickle=False)
        verified['initial_histories']+=len(raw)
        for suite,catalog_id,n in jobs:
            r=by_id[suite,catalog_id]
            env.ids=ids;env.cur_image_name=n;env.pred_boundary_box=None;env.target_boundary_defined=False
            env.nof_steps=0;env.done=False;env.info={'success':False,'total_reward':0};env.set_of_visited_poses=set()
            history=raw[origin[n]];reference_frame=n
            for t,ac in enumerate(history):
                assert ac>=0
                ac=int(ac);cmd=[ac if 1<=ac<=4 else 0,ac-4 if ac>=5 else 0,int(ac==0)]
                assert env.cur_image_name==reference_frame
                if ac:
                    action_name=('propose','forward','backward','left','right','rotate_ccw','rotate_cw')[ac]
                    reference_frame=env.annotations[reference_frame][action_name] or reference_frame
                _,_,done,info=env.step(cmd)
                assert env.cur_image_name==reference_frame
                if ac==0 or done:break
            assert t+1==r['n'] and bool(info['success'])==r['native']
            expected=r['terminal']
            assert (expected is None)==(ac!=0)
            if ac==0:
                assert names[expected]==env.cur_image_name
                prop=env.get_object_candidates();box=[prop[i][target-1] for i in range(4,8)]
                env.define_target_boundary(box,True);env.ids=[target]
                strict=env.check_proposal()[0] if env.pred_boundary_box is not None else False
            else:strict=False
            assert strict==r['exact']
            verified['native_action_steps']+=t+1;verified['official_jobs']+=1;verified['true_native_success']+=r['native']
            verified['exact_target_success']+=strict
    a.out.write_text(json.dumps(dict(checked=verified,masked_sensor_directories_reproduced_all_scores=bool(a.second_traces),
        original_driver_sha256=sha256((a.repo/'RL_agent.py').read_bytes()).hexdigest(),original_environment_sha256=sha256((a.repo/'ActiveVisualObjectSearch.py').read_bytes()).hexdigest()),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','data','traces','details','out'):p.add_argument(n,type=Path)
    p.add_argument('--second-traces',type=Path);audit(p.parse_args())
