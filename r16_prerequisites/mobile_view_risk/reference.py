"""Operational visibility of independently annotated 3-D cuboids in registered depth."""
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from source import HERE,CACHE,REGISTRY,safety

OUTPUT=Path(os.environ.get('MOBILE_RISK_OUTPUT','/tmp/semantic-arkit-outputs'))
CLASSES=('chair','sofa','toilet')
TURNS={'Up':0,'Left':3,'Down':2,'Right':1}
SIGNS=np.array(list(product((-1,1),repeat=3)))
EDGES=[(a,b) for a in range(8) for b in range(a) if np.count_nonzero(SIGNS[a]!=SIGNS[b])==1]

def plausible_box(camera_corners, intrinsics):
    width,height,fx,fy,cx,cy=intrinsics
    z=camera_corners[:,2]
    keep=list(camera_corners[(z>=.10)&(z<=8.)])
    for a,b in EDGES:
        for bound in (.10,8.):
            if (z[a]-bound)*(z[b]-bound)<0:
                t=(bound-z[a])/(z[b]-z[a])
                keep.append(camera_corners[a]+t*(camera_corners[b]-camera_corners[a]))
    if not keep:return False
    p=np.asarray(keep)
    uv=p[:,:2]/p[:,2,None]*[fx,fy]+[cx,cy]
    low=np.maximum([0,0],uv.min(axis=0))
    high=np.minimum([width,height],uv.max(axis=0))
    return bool(np.all(high-low>=12))

def for_frame(out,stamp,frame,annotation,poses,turns):
    im=np.asarray(Image.open(out/f'depth{frame}.png'),dtype=float)*.001
    h,w=im.shape
    K=np.loadtxt(out/f'intrinsics{frame}.txt')
    assert (int(K[0]),int(K[1]))==(w,h)
    _,_,fx,fy,cx,cy=K
    i=int(np.argmin(abs(poses[:,0]-stamp)))
    assert abs(poses[i,0]-stamp)<.00501
    rotation=Rotation.from_rotvec(poses[i,1:4]).as_matrix()
    translation=poses[i,4:7]
    rows,cols=np.nonzero((im>=.10)&(im<=8.))
    depth=im[rows,cols]
    xyz_camera=np.column_stack(((cols-cx)*depth/fx,(rows-cy)*depth/fy,depth))
    xyz_world=(xyz_camera-translation)@rotation
    boxes={k:[] for k in CLASSES}
    plausible={k:False for k in CLASSES}
    for obj in annotation['data']:
        cls=obj['label']
        if cls not in CLASSES:continue
        obb=obj['segments']['obbAligned']
        center=np.asarray(obb['centroid'],dtype=float)
        axes=np.array(obb['normalizedAxes'],dtype=float).reshape(3,3)
        half=np.array(obb['axesLengths'],dtype=float)/2
        assert np.max(abs(axes@axes.T-np.eye(3)))<.015 and np.all(half>0)
        corners=(SIGNS*(half+.03))@axes+center
        plausible[cls]|=plausible_box(corners@rotation.T+translation,K)
        inside=np.all(abs((xyz_world-center)@axes.T)<=half+.03,axis=1)
        if inside.sum()<48:continue
        pix=np.zeros((h,w),dtype=bool);pix[rows[inside],cols[inside]]=True
        rr,cc=np.where(np.rot90(pix,turns))
        rect=[int(cc.min()),int(rr.min()),int(cc.max()+1),int(rr.max()+1)]
        if rect[2]-rect[0]>=12 and rect[3]-rect[1]>=12:
            boxes[cls].append(rect)
    good_depth=len(rows)/(h*w)>=.25
    gold={k:'indeterminate' if annotation['skipped'] else 'positive' if boxes[k] else 'negative' if good_depth and not plausible[k] else 'indeterminate' for k in CLASSES}
    return dict(gold=gold,boxes=boxes,plausible=plausible,valid_depth=len(rows),image_shape=[h,w],source_pose=float(poses[i,0]),time=stamp)

def extract(video):
    vid=video['video_id'];out=CACHE/vid
    manifest=json.loads((out/'source.json').read_bytes())
    for k,v in manifest['members'].items():
        assert hashlib.sha256((out/k).read_bytes()).hexdigest()==v['sha256']
    annotation=json.loads((out/'annotation.json').read_bytes())
    positions=np.loadtxt(out/'poses.txt')
    result=[for_frame(out,t,i,annotation,positions,TURNS[video['sky_direction']]) for i,t in enumerate(manifest['times'])]
    OUTPUT.mkdir(exist_ok=True,parents=True)
    (OUTPUT/(vid+'.reference.json')).write_text(json.dumps(result,separators=(',',':'))+'\n')
    return result

def iou(a,b):
    l=np.maximum(a[:2],b[:2]);r=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(0,r-l))
    area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return float(inter/max(1e-20,area(a)+area(b)-inter))

def record(video,split):
    vid=video['video_id'];out=OUTPUT;frames=[]
    visual=json.loads((out/(vid+'.vision.json')).read_bytes())
    measured=json.loads((out/(vid+'.reference.json')).read_bytes())
    assert len(visual)==len(measured)==3
    for i,(rgb,g) in enumerate(zip(visual,measured)):
        match={k:(max((iou(rgb['box'][k],box) for box in g['boxes'][k]),default=0.) if rgb['box'][k] is not None else 0.) for k in CLASSES}
        frames.append(dict(frame_id=f"{vid}_{g['time']:.3f}",score=rgb['score'],box=rgb['box'],gold=g['gold'],witness_iou=match))
    return dict(visit_id=video['visit_id'],split='evaluation' if split=='test' else split,frames=frames)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('development','calibration','test'));p.add_argument('--assemble',action='store_true');args=p.parse_args()
    safety(args.split)
    videos=json.loads(REGISTRY.read_bytes())[args.split]
    if args.assemble:
        path=OUTPUT/(args.split+'.jsonl');rows=[record(v,args.split) for v in videos]
        path.write_text(''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows))
    else:
        for v in videos:extract(v)
