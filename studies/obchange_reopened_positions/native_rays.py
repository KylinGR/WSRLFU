"""Validate old site occupancy on real short depth rays; no current name is supplied."""
import argparse
import bisect
import collections
import hashlib
import json
import math
import struct
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores,get_typestore
from extract import HERE,xyz,parse_labels,group_names,representative

OFFSETS=np.array([[0,0,0],[.02,0,0],[-.02,0,0],[0,.02,0],[0,-.02,0],[0,0,.02],[0,0,-.02]])
def seconds(stamp):return stamp.sec+stamp.nanosec/1e9
def header(b,i):
    _,s,ns,n=struct.unpack_from("<4I",b,i);i+=16
    return s+ns/1e9,b[i:i+n].decode().strip("/"),i+n
def transforms(body):
    n=struct.unpack_from("<I",body)[0];i=4
    for _ in range(n):
        stamp,parent,i=header(body,i);length=struct.unpack_from("<I",body,i)[0];i+=4
        child=body[i:i+length].decode().strip("/");i+=length
        vals=struct.unpack_from("<7d",body,i);i+=56
        yield parent,child,stamp,vals

def matrix(v):
    out=np.eye(4);out[:3,:3]=Rotation.from_quat(v[3:]).as_matrix();out[:3,3]=v[:3];return out
def build_edges(reader,store):
    static={};dyn=collections.defaultdict(dict);cams=[]
    for c,t,x in reader.messages(connections=[c for c in reader.connections if c.topic in ["/tf","/tf_static"] or c.topic.endswith("/rgb/camera_info")]):
        if c.topic.endswith("camera_info"):
            m=store.deserialize_ros1(x,c.msgtype)
            cams.append((seconds(m.header.stamp),m.header.frame_id.strip("/"),list(np.asarray(m.K).flatten()),list(np.asarray(m.P).flatten()),list(m.D),m.width,m.height))
        else:
            for a,b,t,v in transforms(x):
                if c.topic=="/tf_static":static[(a,b)]=v
                else:dyn[(a,b)][t]=v
    dynamic={}
    for edge,d in dyn.items():
        pairs=sorted(d.items());dynamic[edge]=([k for k,v in pairs],[v for k,v in pairs])
    return static,dynamic,sorted(cams,key=lambda x:x[0])
def chain(start,end,edges):
    todo=collections.deque([(start,[])]);used={start}
    while todo:
        node,path=todo.popleft()
        if node==end:return path
        for e in sorted(edges):
            if node not in e:continue
            child=e[1] if node==e[0] else e[0]
            if child not in used:
                todo.append((child,path+[(e,node==e[0])]));used.add(child)
    return None
def at(edge,t,static,dyn):
    if edge in static:return matrix(static[edge])
    ts,vs=dyn[edge];i=bisect.bisect_left(ts,t)
    if 0<i<len(ts) and ts[i]-t<=.1 and t-ts[i-1]<=.1:
        d=ts[i]-ts[i-1];f=(t-ts[i-1])/d;a=np.array(vs[i-1]);b=np.array(vs[i])
        r=Slerp([0,1],Rotation.from_quat([a[3:],b[3:]]))([f])[0]
        result=np.eye(4);result[:3,:3]=r.as_matrix();result[:3,3]=(1-f)*a[:3]+f*b[:3];return result
    j=min(range(max(0,i-1),min(len(ts),i+1)),key=lambda k:abs(ts[k]-t))
    return matrix(vs[j]) if abs(ts[j]-t)<=.05 else None
def depth_m(m):
    ty={"16UC1":"u2","mono16":"u2","32FC1":"f4"}[m.encoding]
    a=np.asarray(m.data,dtype=np.uint8)
    return np.ndarray((m.height,m.width),dtype=(">" if m.is_bigendian else "<")+ty,buffer=a,strides=(m.step,np.dtype(ty).itemsize)).astype(float)*(.001 if ty=="u2" else 1.)
def samples(path,anchors):
    typ=get_typestore(Stores.ROS1_NOETIC)
    measurements={k:[[] for _ in OFFSETS] for k in anchors}
    summed=collections.Counter()
    with Reader(path) as r:
        static,dyn,cams=build_edges(r,typ);ts=[x[0] for x in cams]
        con=[c for c in r.connections if c.topic.endswith("/depth_registered/image_raw")]
        edges=sorted(set(static)|set(dyn));routes={};last=-math.inf
        for c,bt,x in r.messages(connections=con):
            t,frame,_=header(x,0);summed["all_depth_frames"]+=1
            if t-last<.5:continue
            last=t;summed["sampled"]+=1
            if frame not in routes:routes[frame]=chain("map",frame,edges)
            route=routes[frame]
            if route is None:summed["map_chain_missing"]+=1;continue
            j=bisect.bisect_left(ts,t)
            if not ts:summed["no_intrinsics"]+=1;continue
            k=min(range(max(0,j-1),min(len(ts),j+1)),key=lambda a:abs(ts[a]-t));s,cf,K,P,D,w,h=cams[k]
            if abs(s-t)>.1 or cf!=frame:summed["no_intrinsics"]+=1;continue
            pose=np.eye(4)
            for e,forward in route:
                m=at(e,t,static,dyn)
                if m is None:break
                pose=pose@(m if forward else np.linalg.inv(m))
            else:
                summed["posed_frames"]+=1
                m=typ.deserialize_ros1(x,c.msgtype);depth=depth_m(m);pos=pose[:3,3]
                if (h,w)!=depth.shape:summed["size_mismatch"]+=1;continue
                # Registered depth optical frame corresponds to the RGB rectified projection.
                fx,fy,px,py=P[0],P[5],P[2],P[6]
                for name,q in anchors.items():
                    cam=(q+OFFSETS-pos)@pose[:3,:3]
                    for oi,(xx,yy,zz) in enumerate(cam):
                        if not .4<=zz<=4:continue
                        u=int(np.rint(fx*xx/zz+px));v=int(np.rint(fy*yy/zz+py))
                        if not(1<=u<w-1 and 1<=v<h-1):continue
                        a=depth[v-1:v+2,u-1:u+2]
                        if not(np.isfinite(a).all() and .4<=a.min() and a.max()<=4):continue
                        status="clear" if a.min()>zz+.06 else "near" if abs(a[1,1]-zz)<=.025 else "other"
                        measurements[name][oi].append([t,*pos.tolist(),status])
                continue
            summed["untimed_dynamic_chain"]+=1
    return measurements,{"counts":dict(summed),"chains":routes,"edges":[list(x) for x in edges],"camera_info_count":len(cams),"camera_calibration":cams[0][1:] if cams else None,
                         "coordinate_scope":"Published PCD positions compared with ROS map from timestamped TF; old-visit near control is required."}

def aggregate(rows):
    flags=[]
    for votes in rows:
        clear=[r for r in votes if r[-1]=="clear"];near=sum(r[-1]=="near" for r in votes)
        distinct=any(b[0]-a[0]>=.5 and math.dist(a[1:4],b[1:4])>=.05 for i,a in enumerate(clear) for b in clear[i+1:])
        flags.append(dict(valid=len(votes),near=near,clear=len(clear),adequate_baseline=distinct,clear_rule=bool(distinct and not near)))
    return flags
def anchors_from(archive,records):
    old=records["visits"]["Kitchen/2"];answer={}
    with ZipFile(archive) as z:
        for name,rows in group_names(old).items():
            e,amb=representative(rows)
            if e is None or amb:continue
            plane=old["planes"][str(e["plane"])]
            pts=xyz(z,plane["members"][0])
            possible=[]
            for label,idx,onfloor in parse_labels(z.read(plane["members"][1])):
                if label!=name or onfloor:continue
                sel=np.unique(idx);arr=pts[sel].astype(float);arr=arr[np.isfinite(arr).all(axis=1)]
                if len(arr)>=32:possible.append(arr)
            arr=max(possible,key=len);center=np.median(arr,axis=0)
            answer[name]=arr[np.argmin(np.linalg.norm(arr-center,axis=1))]
    return answer
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("old_bag",type=Path);p.add_argument("new_bag",type=Path);p.add_argument("--source",type=Path,default=HERE/"observations.json");p.add_argument("--out",type=Path,default=HERE);a=p.parse_args()
    anchors=anchors_from(a.archive,json.loads(a.source.read_bytes()));old,oldmeta=samples(a.old_bag,anchors);new,newmeta=samples(a.new_bag,anchors)
    out={};jobs={}
    for name in anchors:
        prior=aggregate(old[name]);current=aggregate(new[name])
        ctrl=prior[0]["near"]>0 and not all(k["clear_rule"] for k in prior)
        jobs[name]={"old":prior,"current":current,"old_control":ctrl,"nominal_later_clear_with_control":ctrl and current[0]["clear_rule"],
                    "robust_later_clear_with_control":ctrl and all(r["clear_rule"] for r in current)}
    out={"source_md5":records_md5 if (records_md5:=json.loads(a.source.read_bytes())["md5"]) else None,"old":oldmeta,"current":newmeta,"jobs":jobs,"anchors":len(anchors),
         "old_control":sum(q["old_control"] for q in jobs.values()),"later_robust_clear":sum(q["robust_later_clear_with_control"] for q in jobs.values()),"later_nominal_clear":sum(q["nominal_later_clear_with_control"] for q in jobs.values())}
    import gzip
    (a.out/"native_ray_frames.json.gz").write_bytes(gzip.compress(json.dumps({"old":old,"new":new},separators=(",",":")).encode(),mtime=0))
    (a.out/"native_rays.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
