"""Audit 12 development-source geometries against Apple's published ARKitScenes utilities."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
COMMIT='474aaa83d7b1c9080619d8485de2d7c885c01fc5'
TARGETS=('chair','sofa','toilet')

def rect(mask):
    ys,xs=np.nonzero(mask)
    if not len(xs):return None
    return [int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]

def turn_box(box,width,height,sky):
    if box is None:return None
    x0,y0,x1,y1=box
    return dict(Up=[x0,y0,x1,y1],Left=[height-y1,x0,height-y0,x1],
                Down=[width-x1,height-y1,width-x0,height-y0],Right=[y0,width-x1,y1,width-x0])[sky]

def could_project(corners,c2w,k,width,height):
    world_to_camera=np.linalg.inv(c2w)
    camera=corners@world_to_camera[:3,:3].T+world_to_camera[:3,3]
    clips=[]
    for a,b in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
        left,right=camera[a],camera[b]
        dz=right[2]-left[2]
        if abs(dz)<1.e-15:
            if .10<=left[2]<=8.:clips.extend([left,right])
            continue
        ts=sorted([(.10-left[2])/dz,(8.-left[2])/dz])
        lo=max(0.,ts[0]);hi=min(1.,ts[1])
        if lo<=hi:clips.extend([left+lo*(right-left),left+hi*(right-left)])
    if not clips:return False
    p=np.asarray(clips)@k.T
    x,y=(p[:,:2]/p[:,2:3]).T
    return min(width,x.max())-max(0.,x.min())>=12 and min(height,y.max())-max(0.,y.min())>=12

def evaluate(args):
    if subprocess.check_output(['git','-C',str(args.official),'rev-parse','HEAD'],text=True).strip()!=COMMIT:
        raise ValueError('Unexpected upstream revision')
    sys.path.insert(0,str(args.official/'threedod/benchmark_scripts'))
    from utils.tenFpsDataLoader import TrajStringToMatrix,extract_gt,generate_point,st2_camera_intrinsics
    if args.split!='development':
        from freeze import verify
        verify()
    visit_descriptions=json.loads(args.registry.read_text())[args.split]
    counts=Counter();max_error=Counter();successful=Counter();test_vision_sha=hashlib.sha256()
    sha_source=Counter();tags=[]
    for reg in visit_descriptions:
        video=reg['video_id'];root=args.cache/video
        source=json.loads((root/'source.json').read_text())
        assert reg==source['visit']
        for local,info in sorted(source['members'].items()):
            data=(root/local).read_bytes()
            assert len(data)==info['bytes'] and hashlib.sha256(data).hexdigest()==info['sha256']
            sha_source['member_digests']+=1
        src=json.loads((root/'annotation.json').read_text());objects={v['uid']:v for v in src['data']}
        if objects:
            skipped,official_corners,_,_,labels,uids=extract_gt(root/'annotation.json')
            if skipped:
                counts['skipped_annotation_visits']+=1
        else:official_corners,labels,uids=[],[],[]
        by_target=[]
        for corners,label,uid in zip(official_corners,labels,uids):
            if label not in TARGETS:continue
            ob=objects[uid]['segments']['obbAligned'];axes=np.array(ob['normalizedAxes']).reshape(3,3)
            center=np.asarray(ob['centroid']);dims=np.asarray(ob['axesLengths'])
            analytic=center+np.array(list(itertools.product((-1,1),repeat=3)))*(dims/2)@axes
            delta=np.linalg.norm(analytic[:,None,:]-corners[None,:,:],axis=-1)
            deviation=float(delta.min(1).max());assert deviation<1e-10
            max_error['world_box_corner_m']=max(max_error['world_box_corner_m'],deviation)
            counts['official_target_boxes']+=1
            by_target.append((uid,label,corners,center,dims,axes))
        lines=[l for l in (root/'poses.txt').read_text().splitlines() if l.strip()]
        time_pose=[(float(l.split()[0]),l) for l in lines]
        sky=reg['sky_direction'];quad_turn={'Up':0,'Left':-1,'Down':2,'Right':1}[sky]
        raw_vision=(args.outputs/(video+'.vision.json')).read_bytes()
        official_receipts=json.loads((args.outputs/(video+'.reference.json')).read_bytes())
        test_vision_sha.update(raw_vision);vision=json.loads(raw_vision);assert len(vision)==3
        for i,stamp in enumerate(source['times']):
            t,line=min(time_pose,key=lambda pair:(abs(pair[0]-stamp),pair[0]))
            max_error['time_skew_seconds']=max(max_error['time_skew_seconds'],abs(t-stamp))
            _,c2w=TrajStringToMatrix(line)
            vals=np.array(list(map(float,line.split()[1:])))
            R=Rotation.from_rotvec(vals[:3]).as_matrix();tr=vals[3:]
            depth=np.asarray(Image.open(root/f'depth{i}.png'),dtype=np.float64)/1000
            rgb=np.asarray(Image.open(root/f'frame{i}.png'))
            height,width=depth.shape
            assert rgb.shape==(height,width,3)
            k=st2_camera_intrinsics(root/f'intrinsics{i}.txt')
            pts,sampled=generate_point(rgb,depth,k,1,True,c2w)
            y,x=np.where(depth!=0);d=depth[y,x]
            assert np.array_equal(rgb[y,x],sampled)
            rays=np.column_stack(((x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d))
            planned=(rays-tr)@R
            assert pts.shape==planned.shape
            delta=float(np.abs(pts-planned).max()) if len(pts) else 0.
            max_error['world_depth_xyz_m']=max(max_error['world_depth_xyz_m'],delta);assert delta<1e-9
            counts['finite_depth_pixels']+=len(d);counts['rgb_depth_frames']+=1
            upright=np.rot90(rgb,quad_turn);uw,uh=upright.shape[1],upright.shape[0]
            for cat in TARGETS:
                s=vision[i]['score'][cat];bbox=vision[i]['box'][cat]
                if bbox is None:assert s==0
                else:
                    x0,y0,x1,y1=bbox;assert 0<=x0<x1<=uw and 0<=y0<y1<=uh and .05<=s<=1
                    successful[cat]+=1
            adjudication_boxes={cat:[] for cat in TARGETS};plausible={cat:False for cat in TARGETS}
            valid=(d>=.10)&(d<=8.);good_depth=np.count_nonzero(valid)>=width*height*.25
            for uid,label,corners,center,dims,axes in by_target:
                low=corners[2]
                # Use three edges of Apple's original corner list; point 2 has edges to 1, 3 and 6.
                edge=np.stack((corners[1]-low,corners[3]-low,corners[6]-low))
                coeff=(pts-low)@np.linalg.inv(edge)
                mask_full=((coeff>=0)&(coeff<=1)).all(1)
                mask_analytic=(np.abs((planned-center)@axes.T)<=dims*.5).all(1)
                diff=int(np.count_nonzero(mask_analytic!=mask_full))
                counts['point_inside_obb_disagreements']+=diff
                counts['point_obb_pair_tests']+=len(pts)
                if diff:
                    # Author axes can be rounded. Keep discrepancies rather than substituting either answer.
                    counts['objects_with_membership_disagreement']+=1
                field=np.zeros((height,width),dtype=bool);field[y[mask_full],x[mask_full]]=True
                box_native=rect(field);box_upright=rect(np.rot90(field,quad_turn))
                assert turn_box(box_native,width,height,sky)==box_upright
                if box_native:counts['nonempty_target_point_rectangles']+=1
                lengths=np.linalg.norm(edge,axis=1)
                expanded=(corners-center)@np.linalg.inv(edge)
                expanded=(expanded*((lengths+.06)/lengths))@edge+center
                plausible[label]|=could_project(expanded,c2w,k,width,height)
                test=np.logical_and(coeff>=(-.03/lengths),coeff<=1+.03/lengths).all(1)&valid
                if np.count_nonzero(test)>=48:
                    mat=np.zeros((height,width),bool);mat[y[test],x[test]]=True
                    upright_box=turn_box(rect(mat),width,height,sky)
                    u,v,U,V=upright_box
                    if min(U-u,V-v)>=12:adjudication_boxes[label].append(upright_box)
            rec=official_receipts[i];assert rec['time']==stamp and rec['source_pose']==t
            assert rec['valid_depth']==np.count_nonzero(valid)
            for cat in TARGETS:
                assert sorted(rec['boxes'][cat])==sorted(adjudication_boxes[cat]),(video,i,cat,rec,adjudication_boxes)
                assert rec['plausible'][cat]==plausible[cat],(video,i,cat,'plausibility')
                sign=('indeterminate' if src['skipped'] else 'positive' if adjudication_boxes[cat] else 'negative' if good_depth and not plausible[cat] else 'indeterminate')
                assert rec['gold'][cat]==sign
                counts['primary_'+sign]+=1
                counts['primary_frame_categories_verified']+=1
            tags.append({'video':video,'frame':i,'timestamp':stamp,'positive_z_points':len(pts)})
    return {'split':args.split,'visits':len(visit_descriptions),'official_commit':COMMIT,'counts':dict(counts),
            'max_error':dict(max_error),'source_hashes_checked':dict(sha_source),'nonzero_detector_fields':dict(successful),
            'vision_concatenated_sha256':test_vision_sha.hexdigest()}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--official',type=Path,required=True)
    parser.add_argument('--split',choices=('development','calibration','test'),default='development')
    parser.add_argument('--registry',type=Path,default=HERE/'registry.json')
    parser.add_argument('--cache',type=Path,default=Path('/tmp/semantic-arkit-frames'))
    parser.add_argument('--outputs',type=Path,default=Path('/tmp/semantic-arkit-outputs'))
    args=parser.parse_args();print(json.dumps(evaluate(args),indent=2,sort_keys=True))
