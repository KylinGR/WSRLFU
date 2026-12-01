"""Independently re-read the archived Blosc payloads and the raw Spot SE(3) transforms."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/"quadruped_field/deps"))
sys.path.insert(0,str(STUDIES/"field_visibility/deps"))
from numcodecs import get_codec
import h5py

def array(tar, path):
    attrs=json.load(tar.extractfile(path+"/.zarray"))
    shape=attrs["shape"]; chunks=attrs["chunks"]
    counts=np.ceil(np.divide(shape,chunks)).astype(int)
    out=np.zeros(shape,dtype=attrs["dtype"])
    for idx in np.ndindex(*counts):
        name=".".join(map(str,idx)); data=tar.extractfile(path+"/"+name).read()
        uncompressed=get_codec(attrs["compressor"]).decode(data)
        tile=np.frombuffer(uncompressed,dtype=attrs["dtype"]).reshape(chunks,order=attrs["order"])
        offsets=np.multiply(idx,chunks)
        slices=tuple(slice(j,min(j+w,n)) for j,w,n in zip(offsets,chunks,shape))
        sub=tuple(slice(0,s.stop-s.start) for s in slices)
        out[slices]=tile[sub]
    return out

def gaps(t,limit):
    start=0
    for i in range(1,len(t)):
        if t[i]-t[i-1]>limit:
            yield start,i;start=i
    yield start,len(t)

def gate(t,z,flags,start,dwell,maxheight):
    i=start
    while i<len(t):
        if not flags[i]:i+=1;continue
        j=i
        while j<len(t) and flags[j] and t[j]-t[i]<dwell:j+=1
        if j<len(t) and flags[j] and (maxheight is None or max(z[i:j+1])-min(z[i:j+1])<=maxheight):return j
        i+=1
    return None

def track(t,p,i,ref,mode,sign):
    z=(p[:,2]-ref[2])*sign
    if mode=="spot":near=np.linalg.norm(p-ref,axis=1)<=1.5
    else:near=np.linalg.norm(p[:,:2]-ref[:2],axis=1)<=1.5
    starts=np.logical_and(near,abs(z)<=.35)
    ends=z >= (3.3 if mode=="spot" else 2.4)
    endpoints=[]
    while True:
        j=gate(t,z,ends,i+1,1.5,.2)
        if j is None:break
        endpoints.append((i,j));k=gate(t,z,starts,j+1,1.,None)
        if k is None:break
        endpoints.append((j,k));i=k
    return endpoints

def independent_pairs(p, intervals):
    out=[]
    for (i,j),(k,l) in combinations(intervals,2):
        if not (j<=k or l<=i): continue
        if (p[j,2]-p[i,2])*(p[l,2]-p[k,2])<=0: continue
        dz=[abs(p[i,2]-p[k,2]),abs(p[j,2]-p[l,2])]
        xy=[np.hypot(*(p[i,:2]-p[k,:2])),np.hypot(*(p[j,:2]-p[l,:2]))]
        low=max(sorted((p[i,2],p[j,2]))[0],sorted((p[k,2],p[l,2]))[0])
        high=min(sorted((p[i,2],p[j,2]))[1],sorted((p[k,2],p[l,2]))[1])
        sequence=[p[i:j+1],p[k:l+1]]
        values=[]
        for n in range(6):
            lb=low+(2+n)/10*(high-low);ub=low+(3+n)/10*(high-low)
            vs=[s[(s[:,2]>=lb)&(s[:,2]<ub),:2] for s in sequence]
            values.append(float(min(cKDTree(vs[1]).query(vs[0])[0])) if all(len(v) for v in vs) else None)
        out.append(dict(intervals=[[int(i),int(j)],[int(k),int(l)]],xy=xy,z=dz,within_gates=bool(max(xy)<=1.5 and max(dz)<=.35),midband_distance_m=values))
    return out

def main(screen,cache,stata_root=Path("/tmp/semantic-stata-return")):
    out=dict(spot={},anymal={},stata={},go2={})
    for g in screen["grandtour"]:
        if not g["explicit_multifloor"]:continue
        mission=g["id"];arch=cache/"archives"/mission/"data/prism_position.tar"
        if not arch.is_file():
            assert "prism_position" not in g["publisher_topics"];out["anymal"][mission]={"no_published_prism":True};continue
        with tarfile.open(arch) as tar:
            t=array(tar,"prism_position/timestamp");p=array(tar,"prism_position/point")
        assert len(t)==g["raw_rows"] and (np.diff(t)>0).all() and np.isfinite(p).all()
        blocks=list(gaps(t,.5));assert len(blocks)==g["blocks"]
        np.testing.assert_allclose(max(np.ptp(p[i:j,2]) for i,j in blocks),g["widest_block_height_m"])
        found=[];largest_step=0;at=None
        for i,j in blocks:
            h=np.abs(np.diff(p[i:j,2])); k=int(h.argmax()) if len(h) else None
            if k is not None and h[k]>largest_step:
                largest_step=h[k];at=[int(i+k),int(i+k+1)]
            portion=t[i:j]; valid=next((k for k in range(len(portion)) if portion[k]-portion[0]>=2.),None)
            if valid is None or np.ptp(p[i:i+valid+1,2])>.35:continue
            ref=np.median(p[i:i+valid+1],axis=0)
            for sign in (-1,1):
                for a,b in track(portion,p[i:j],valid,ref,"prism",sign):found.append([a+i,b+i])
        assert sorted(found)==g["legs"]
        out["anymal"][mission]=dict(legs=found,widest_block_height_m=g["widest_block_height_m"],largest_adjacent_height_step_m=largest_step,
                                 step_duration_s=float(t[at[1]]-t[at[0]]),step_indices=at,
                                 largest_continuous_z_step_speed_mps=float(largest_step/(t[at[1]]-t[at[0]])))
    for s in screen["m3ed"]:
        f=STUDIES/"field_multifloor/natural_return/source"/(s["name"]+"_pose_gt.h5")
        with h5py.File(f) as src:
            ts=src["ts"][:].astype(float)*1e-6;transforms=src["Ln_T_L0"][:]
        ts-=ts[0];R=transforms[:,:3,:3]; xyz=-np.einsum("nji,nj->ni",R,transforms[:,:3,3])
        i=next(i for i,t in enumerate(ts) if t>=3.)
        found=track(ts,xyz,i,xyz[i],"spot",1)
        assert [list(x) for x in found]==s["legs"]
        matches=independent_pairs(xyz,found)
        expected=[p for p in s["pairs"] if p["same_direction"]]
        assert len(matches)==len(expected)
        for observed,registered in zip(matches,expected):
            np.testing.assert_allclose(observed["z"],registered["endpoint_z_m"],atol=1e-5,rtol=0)
            np.testing.assert_allclose(observed["xy"],registered["endpoint_xy_m"],atol=1e-5,rtol=0)
            if observed["within_gates"]:
                np.testing.assert_allclose(observed["midband_distance_m"],registered["middle_band_min_xy_m"],atol=1e-5,rtol=0)
        out["spot"][s["name"]]=dict(poses=len(ts),legs=found,same_direction_pairs=matches)
    registry=json.loads((STUDIES/"stata_floor_return/registry.json").read_bytes())
    poses=sorted(stata_root.glob("*.poses"))
    cols=set();samples=0
    for pose in poses:
        with pose.open() as f:
            for line in f:
                row=line.strip().split(",");cols.add(len(row));samples+=1
    assert cols=={4}
    out["stata"]=dict(floor2_return_entries=len(registry),paired_eligible=sum(r["eligible"] for r in registry),
                      posed_floor2_files=len(poses),scan_files=len(list(stata_root.glob("*.scans"))),
                      cols_time_x_y_heading=list(cols),pose_rows=samples)
    native=json.loads((STUDIES/"field_multifloor/summary.json").read_bytes())
    out["go2"]={n:{k:x[k] for k in ("samples","max_gap_s","z_range_m","n_gaps_gt_1s")} for n,x in native.items()}
    return out
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=Path("/tmp/semantic-grandtour-future"))
    args=ap.parse_args();s=json.loads((HERE/"screen.json").read_bytes());result=main(s,args.cache)
    (HERE/"native_checks.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
