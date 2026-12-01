"""Recover every non-injective real-camera pair with identical first motor command and opposite old visibility."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

from score import ACTIONS


def digest(p):return sha256(p.read_bytes()).hexdigest()


def angle(v):return float(np.degrees(np.arctan2(v[0],v[2])))


def geometry(a):
    data=json.loads((a.traces/'index.json').read_bytes());allcases=[];distinct=set()
    for key,cohort in data.items():
        room,target=cohort['room'],cohort['target'];p=a.data/room
        names=cohort['names'];index={n:i for i,n in enumerate(names)}
        native=json.loads((p/'annotations_new.json').read_bytes())
        mat=loadmat(p/'image_structs.mat',squeeze_me=True,struct_as_record=False)
        poses={z.image_name:z for z in mat['image_structs']}
        arr=np.load(a.traces/(key+'.npy'));groups=defaultdict(list)
        for old,cmd in enumerate(arr[:,0]):
            frame=names[old];dest=native[frame][ACTIONS[cmd]] if cmd else ''
            if dest and dest!=frame:groups[(dest,int(cmd),cohort['initial_proposal_available'][old])].append(old)
        def view(frame):
            pose=poses[frame];v=pose.direction;reg=native[frame].get('faster_rcnn_proposals')
            annotated=[b for b in native[frame]['bounding_boxes'] if b[4]==target]
            return dict(frame=frame,cluster=int(pose.cluster_id),camera=int(pose.camera_id),
                        scaled_world_pos=pose.scaled_world_pos.tolist(),direction=v.tolist(),yaw_xz_deg=angle(v),
                        named_boxes=[dict(xyxy=b[:4],area=(b[2]-b[0])*(b[3]-b[1]),difficulty=b[5],extra_source_columns=b[6:]) for b in annotated],
                        named_proposal_box=[reg[z][target-1] for z in range(4,8)] if reg else None,
                        named_proposal_confidence=reg[3][target-1] if reg else None,
                        original_feature_sha256=digest(p/'bottleneck'/(frame[:-4]+'.npy')),
                        complete_native_sensor_input_sha256=cohort['observation_sha256'][index[frame]])
        for (frame,command,flag),olds in groups.items():
            if len({any(b[4]==target for b in native[names[o]]['bounding_boxes']) for o in olds})<2:continue
            pasts=[view(names[o]) for o in olds]
            assert len(pasts)==2 and pasts[0]['cluster']!=pasts[1]['cluster']
            nextactions=[int(arr[o,1]) for o in olds];assert len(set(nextactions))==1
            successor=native[frame][ACTIONS[nextactions[0]]]
            assert successor and successor not in [z['frame'] for z in pasts]+[frame]
            cu=view(frame);ne=view(successor)
            pos=[np.asarray(s['scaled_world_pos']) for s in pasts];c=np.asarray(cu['scaled_world_pos']);n=np.asarray(ne['scaled_world_pos'])
            key2=(room,tuple(sorted(z['cluster'] for z in pasts)),cu['cluster'])
            distinct.add(key2)
            allcases.append(dict(room=room,target=target,source_capture=room,old_bit=flag,incoming_command=ACTIONS[command],common_command=ACTIONS[nextactions[0]],old_views=pasts,present_view=cu,next_view=ne,
                 old_camera_center_separation_native=float(np.linalg.norm(pos[0]-pos[1])),
                 old_yaw_difference_deg=abs((pasts[0]['yaw_xz_deg']-pasts[1]['yaw_xz_deg']+180)%360-180),
                 incoming_world_displacements=[(c-z).tolist() for z in pos],incoming_lengths_native=[float(np.linalg.norm(c-z)) for z in pos],
                 common_step_length_native=float(np.linalg.norm(c-n)),common_step_translates_station=cu['cluster']!=ne['cluster'],
                 legal_next_destinations=len({native[frame][q] for q in ACTIONS[1:] if native[frame][q]}),
                 pose_file_sha256=digest(p/'image_structs.mat'),annotation_file_sha256=digest(p/'annotations_new.json')))
    assert len(allcases)==5 and len(distinct)==5
    actual={'source_location_triplets':len(distinct),'groups':allcases,'original_scan_names':sorted({z['room'] for z in allcases})}
    a.out.write_text(json.dumps(actual,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','traces','out'):p.add_argument(k,type=Path)
    geometry(p.parse_args())
