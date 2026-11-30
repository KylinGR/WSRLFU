"""Direct Cartesian perturbations on recorded beams, including all 298 original witness endings."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from run import BASE, CONFIG, P, centers_from_pose, native_pose


def direct(r, ux, uy, origin_x, origin_y, center, R, threshold, margin):
    x=center[0]-origin_x; y=center[1]-origin_y
    hit=(origin_x + r*ux - center[0])**2+(origin_y + r*uy-center[1])**2<=R**2
    if np.count_nonzero(hit)>=threshold:
        return 1
    signed=x*uy-y*ux
    valid=np.abs(signed)<=R
    t_far=x*ux+y*uy+np.sqrt(np.maximum(0,R*R-signed*signed))
    return 0 if not hit.any() and np.count_nonzero(valid & (t_far>=0)&(r>=t_far+margin))>=threshold else 2


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=Path("/tmp/semantic-stata-return"))
    args=parser.parse_args()
    catalog=json.loads((BASE/"receipts_0.20.json").read_text())
    settings=("nominal","primary","primary_range","primary_anchor","5cm_anchor_range")
    counts=dict(physical_endings=0,additional_probes=0,cartesian_transforms=0,definite_surface_checks=0,definite_clear_checks=0,
                possible_surface_checks=0,possible_clear_checks=0,global_rigid_checks=0)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp);binary=tmp/"bounds"
        subprocess.run(["g++","-O3","-std=c++17",P/"beam_bounds.cpp","-o",binary],check=True)
        (tmp/"config").write_text("".join(" ".join(map(str,CONFIG[cf]))+"\n" for cf in settings))
        for route in catalog:
            name=route["log"]; parts=route["parts"]
            anchors,centers=centers_from_pose(*native_pose(args.raw/f"{name}_part{parts[0]}.poses"))
            with (tmp/"sites").open("w") as f:
                for j,(x,y) in enumerate(centers):
                    time,placement=anchors[j//4]
                    print(float(x),float(y),placement,time,file=f)
            for phase,part in enumerate(parts):
                prefix=args.raw/f"{name}_part{part}"
                t,poses=native_pose(prefix.with_suffix(".poses"))
                examples=[]
                for j in range(40):
                    sheet=route["jobs"][j//4][("outbound","returning")[phase]][j%4]
                    if sheet:
                        examples.append((int(np.searchsorted(t,sheet["end_us"])),j))
                        counts["physical_endings"]+=1
                for k,i in enumerate(np.linspace(0,len(t)-1,9,dtype=int)):
                    examples.append((int(i),(k*7+3)%40))
                    counts["additional_probes"]+=1
                indexes=sorted({i for i,_ in examples})
                order={i:k for k,i in enumerate(indexes)}
                raw={}
                with prefix.with_suffix(".scans").open("rb") as source,(tmp/"scans").open("wb") as selected:
                    for i,line in enumerate(source):
                        if i in order:
                            selected.write(line);raw[i]=np.fromstring(line,sep=",")
                with prefix.with_suffix(".poses").open("rb") as source,(tmp/"poses").open("wb") as selected:
                    for i,line in enumerate(source):
                        if i in order:selected.write(line)
                subprocess.run([binary,tmp/"poses",tmp/"scans",tmp/"sites",tmp/"config",tmp/"bits","1"],check=True)
                bits=np.fromfile(tmp/"bits",dtype=np.uint8).reshape(len(indexes),len(settings),40)
                for i,j in examples:
                    scan=raw[i];pose=poses[i];site=centers[j];place=anchors[j//4][1]
                    data=scan[4:];ok=np.isfinite(data)&(data>=.05)&(data<=30)
                    r=data[ok];idx=np.flatnonzero(ok)
                    nominal=pose[2]+scan[1]+scan[2]*idx
                    u=np.cos(nominal);v=np.sin(nominal)
                    sv=direct(r,u,v,pose[0],pose[1],site,.20,3,.25)
                    a=.723;R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                    trans=np.array([5.31,-2.72]);p=R@pose[:2]+trans
                    assert direct(r,np.cos(nominal+a),np.sin(nominal+a),p[0],p[1],R@site+trans,.20,3,.25)==sv
                    counts["global_rigid_checks"]+=1
                    for z,cf in enumerate(settings):
                        T,A,L,H,D,k,margin=CONFIG[cf];A=np.deg2rad(A)
                        flags=int(bits[order[i],z,j])
                        for test in range(1 if cf=="nominal" else 17):
                            angle=(test*2*np.pi/13 + (idx*.827 if test>=13 else 0))
                            sign=np.where(((idx+test)%3)>0,1.,-1.) if test>=13 else (1 if test%2 else -1)
                            rotated=nominal+A*sign
                            anchor_shift=np.zeros(2)
                            if H:
                                ang=test*1.137
                                # Realizable translation and independent yaw of the original anchor.
                                original=anchors[j//4]
                                heading=native_heading_by_direction(site,centers[j//4*4:(j//4+1)*4], j%4)
                                anchor_shift=T*np.array([np.cos(ang),np.sin(ang)])+place*(np.array([np.cos(heading+A),np.sin(heading+A)])-np.array([np.cos(heading),np.sin(heading)]))
                            state=direct(r+L*sign,np.cos(rotated),np.sin(rotated),pose[0]+T*np.cos(angle),pose[1]+T*np.sin(angle),site+anchor_shift,D,k,margin)
                            counts["cartesian_transforms"]+=1
                            if flags&1:
                                assert state==1;counts["definite_surface_checks"]+=1
                            if flags&4:
                                assert state==0;counts["definite_clear_checks"]+=1
                            if state==1:
                                assert flags&2;counts["possible_surface_checks"]+=1
                            if state==0:
                                assert flags&8;counts["possible_clear_checks"]+=1
    (P/"audit.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts)


def native_heading_by_direction(site,ring,direction):
    original=(ring[0]+ring[2])*.5
    delta=site-original
    return np.arctan2(delta[1],delta[0])


if __name__=="__main__":
    main()
