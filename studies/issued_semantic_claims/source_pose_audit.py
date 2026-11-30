"""Optional from-source validation of all five registration offsets using Apple's camera convention."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
PIN="474aaa83d7b1c9080619d8485de2d7c885c01fc5"
CLASSES=("chair","sofa","toilet")
SETTINGS={"nominal":(0,0),"left05":(-.05,0),"right05":(.05,0),"rotate_minus2":(0,-2),"rotate_plus2":(0,2)}
def source_bytes(path):
    return sha256(path.read_bytes()).hexdigest()
def iou(a,b):
    wi=max(0,min(a[2],b[2])-max(a[0],b[0]))
    he=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda p:max(0,p[2]-p[0])*max(0,p[3]-p[1])
    return wi*he/max(1e-30,area(a)+area(b)-wi*he)
def audit_visit(inputs):
    import utils.tenFpsDataLoader as apple
    from reference_audit import could_project,turn_box
    visit,record,poses,raw,features=inputs
    vid=visit["video_id"];root=raw/vid
    src=json.loads((root/"source.json").read_text());assert src["visit"]==visit
    counts=Counter(verified_visits=1)
    for name,v in src["members"].items():
        assert source_bytes(root/name)==v["sha256"]
        counts["verified_original_member_digests"]+=1
    # The stored actual citation box also matches the independent frozen visual-inference archive.
    with np.load(features/(vid+".npz")) as pred:
        raw_box=np.array(pred["box"],dtype=float)
        raw_box[~np.isfinite(raw_box)]=-1
        assert np.array_equal(raw_box,np.array(record["box"],float))
    annotation=json.loads((root/"annotation.json").read_text())
    boxes=[]
    if annotation["data"]:
        _,corners,centers,_,cats,_=apple.extract_gt(root/"annotation.json")
        for vertices,center,cat in zip(corners,centers,cats):
            if cat not in CLASSES:continue
            edge=np.stack([vertices[i]-vertices[2] for i in (1,3,6)])
            lengths=np.linalg.norm(edge,axis=1);inv_edge=np.linalg.inv(edge)
            enlarged=((vertices-center)@inv_edge*((lengths+.06)/lengths))@edge+center
            boxes.append((cat,vertices[2],inv_edge,.03/lengths,enlarged))
    lines=[(float(l.split()[0]),l) for l in (root/"poses.txt").read_text().splitlines() if l.strip()]
    sky=visit["sky_direction"]
    for t,stamp in enumerate(src["times"]):
        closest,line=min(lines,key=lambda x:abs(x[0]-stamp));assert abs(closest-stamp)<.00501
        _,native=apple.TrajStringToMatrix(line)
        K=apple.st2_camera_intrinsics(root/f"intrinsics{t}.txt")
        depth=np.array(Image.open(root/f"depth{t}.png"),float)/1000.
        h,w=depth.shape;y,x=np.where((depth>=.1)&(depth<=8))
        d=depth[y,x]; go=len(d)>=.25*w*h
        rays=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T*d[:,None]
        for p,(dx,ang) in SETTINGS.items():
            z=radians(ang);delta=np.eye(4)
            delta[:3,:3]=[[cos(z),0,sin(z)],[0,1,0],[-sin(z),0,cos(z)]]
            delta[0,3]=dx
            altered=native@np.linalg.inv(delta)
            pts=rays@altered[:3,:3].T+altered[:3,3]
            plausible={c:False for c in CLASSES}
            rect={c:[] for c in CLASSES}
            for cat,corner,inv_edge,pad,enlarged in boxes:
                plausible[cat]|=could_project(enlarged,altered,K,w,h)
                zc=(pts-corner)@inv_edge
                valid=((zc>=-pad)&(zc<=1+pad)).all(1)
                if np.count_nonzero(valid)>=48:
                    rx,ry=x[valid],y[valid]
                    b=turn_box([int(rx.min()),int(ry.min()),int(rx.max())+1,int(ry.max())+1],w,h,sky)
                    if min(b[2]-b[0],b[3]-b[1])>=12:rect[cat].append(b)
            for c,cat in enumerate(CLASSES):
                g=-1 if annotation["skipped"] else (1 if rect[cat] else 0 if go and not plausible[cat] else -1)
                overlap=int(any(iou(record["box"][t][c],box)>=.5 for box in rect[cat]))
                counts["pose_frame_class_checks"]+=1
                counts["reference_sign_mismatches"]+=int(g!=poses[p]["gold"][t][c])
                counts["actual_box_overlap_flag_mismatches"]+=int(overlap!=poses[p]["overlap"][t][c])
    return counts
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",required=True,type=Path);p.add_argument("--source",required=True,type=Path)
    p.add_argument("--features",required=True,type=Path);p.add_argument("--upstream-audit",required=True,type=Path)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    assert subprocess.check_output(["git","-C",str(a.official),"rev-parse","HEAD"],text=True).strip()==PIN
    sys.path.insert(0,str(a.official/"threedod"/"benchmark_scripts"));sys.path.insert(0,str(a.upstream_audit))
    result={};registry=json.loads((HERE/"registry.json").read_text())
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ("calibration","test"):
            decode=lambda f:[json.loads(l) for l in (HERE/f).read_text().splitlines()]
            data=decode(part+"_values.jsonl");poses=decode(part+"_poses.jsonl")
            counts=Counter()
            for c in ex.map(audit_visit, [(v,r,p,a.source,a.features) for v,r,p in zip(registry[part],data,poses,strict=True)],chunksize=2):
                counts.update(c)
            result[part]=dict(counts);print(part,dict(counts),flush=True)
    with a.output.open("x") as out:json.dump(result,out,indent=2,sort_keys=True);out.write("\n")
