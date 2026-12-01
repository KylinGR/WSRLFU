"""Count actual alternative cross-floor paths in locally held robot field records."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path.insert(0, str(STUDIES / "quadruped_field/deps"))
sys.path.insert(0, str(STUDIES / "field_visibility/deps"))
import h5py
import zarr

CANDIDATES = ("2024-11-18-13-48-19", "2024-11-18-17-31-36", "2024-12-09-11-28-28")
M3ED = ("spot_indoor_stairs", "spot_indoor_stairwell", "spot_indoor_building_loop")
SPOT = STUDIES / "field_multifloor/natural_return"

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def first(t,z,eligible,first,dwell,max_z=None):
    for i in range(first,len(t)):
        end=int(np.searchsorted(t,t[i]+dwell))
        if end == len(t): break
        if not eligible[i:end+1].all(): continue
        if max_z is None or np.ptp(z[i:end+1]) <= max_z: return end
    return None

def legs(t,p,start,ref,sign,threshold):
    signed=(p[:,2]-ref[2])*sign
    near=(np.linalg.norm(p[:,:2]-ref[:2],axis=1)<=1.5) & (abs(signed)<=.35)
    rows=[]
    while start+1 < len(t):
        high=first(t,signed,signed>=threshold,start+1,1.5,.2)
        if high is None: break
        rows.append((start,high))
        low=first(t,signed,near,high+1,1.)
        if low is None: break
        rows.append((high,low))
        start=low
    return rows

def compare(t,p,legs):
    rows=[]
    for (a,b),(c,d) in itertools.combinations(legs,2):
        if not (b<=c or d<=a): continue
        z1=p[b,2]-p[a,2];z2=p[d,2]-p[c,2]
        dst=np.linalg.norm(p[[a,b],:2]-p[[c,d],:2],axis=1)
        dz=np.abs(p[[a,b],2]-p[[c,d],2])
        pair=dict(intervals=[[a,b],[c,d]],same_direction=bool(z1*z2>0),
                  endpoint_xy_m=dst.tolist(),endpoint_z_m=dz.tolist())
        rows.append(pair)
        if z1*z2<=0 or np.any(dst>1.5) or np.any(dz>.35):continue
        if max(max(np.diff(t[a:b+1])),max(np.diff(t[c:d+1])))>.5:continue
        lo=max(min(p[[a,b],2]),min(p[[c,d],2]))
        hi=min(max(p[[a,b],2]),max(p[[c,d],2]))
        edges=lo+np.linspace(.2,.8,7)*(hi-lo)
        dist=[]
        for lower,upper in zip(edges,edges[1:]):
            strips=[]
            for block in (p[a:b+1],p[c:d+1]):
                strips.append(block[(block[:,2]>=lower)&(block[:,2]<upper),:2])
            dist.append(float(cdist(*strips).min()) if all(map(len,strips)) else None)
        pair["middle_band_min_xy_m"]=dist
        pair["split"]={str(k):bool(all(x is not None for x in dist) and sum(x>=k for x in dist)>=3)
                       for k in (.75,1.5,2.)}
    return rows

def grand(cache):
    catalog=read(STUDIES/"quadruped_field/sources/missions.json")
    wanted=read(STUDIES/"field_receipt_opportunity/catalog.json")
    assert {a["id"] for a in wanted} == {a["date_time"] for a in catalog}
    topics=read(cache/"publisher.json")
    assert topics["sha"]=="af6b6dd6f91696f8ec8c98134e195514834911b2"
    topics={a["rfilename"]:a for a in topics["siblings"]}
    rows=[]
    for m in catalog:
        mid=m["date_time"]
        src=cache/"decoded"/mid
        names=sorted(x.name for x in src.glob("*") if x.is_dir())
        row=dict(id=mid,name=m["name"],explicit_multifloor=mid in CANDIDATES,local_topics=names)
        rows.append(row)
        if mid not in CANDIDATES:continue
        row["source_description"]=next(x["value"] for x in m["tags"] if x["type"]=="Description")
        row["publisher_topics"]={p.split("/")[-1][:-4]:v["size"] for p,v in topics.items() if p.startswith(mid+"/data/") and p.endswith(".tar")}
        if "prism_position" not in names:continue
        archive=cache/"archives"/mid/"data/prism_position.tar"
        assert digest(archive)==topics[mid+"/data/prism_position.tar"]["lfs"]["sha256"]
        group=zarr.open_group(str(src/"prism_position"),mode="r")
        t=np.asarray(group["timestamp"]);p=np.asarray(group["point"])
        row["source_sha256"]=digest(archive)
        row["raw_rows"]=len(t);ok=np.isfinite(t)&np.isfinite(p).all(axis=1)
        t,p=t[ok],p[ok];row["finite_rows"]=len(t)
        idx=np.flatnonzero(np.r_[True,np.diff(t)>0]) if len(t) else []
        t,p=t[idx],p[idx]
        assert (np.diff(t)>0).all()
        row["unique_times"]=len(t)
        if len(t)<2:continue
        gap=np.diff(t);groups=np.split(np.arange(len(t)),np.flatnonzero(gap>.5)+1)
        blocklegs=[];qualifying_starts=0
        for g in groups:
            ts,ps=t[g],p[g];k=np.searchsorted(ts,ts[0]+2.)
            if k>=len(ts) or np.ptp(ps[:k+1,2])>.35:continue
            qualifying_starts+=1
            median=np.median(ps[:k+1],axis=0)
            for sign in (-1,1):
                blocklegs.extend((int(g[a]),int(g[b])) for a,b in legs(ts,ps,k,median,sign,2.4))
        blocklegs=sorted(set(blocklegs))
        row.update(duration_s=float(t[-1]-t[0]),height_span_m=float(np.ptp(p[:,2])),
                   gaps_gt_half_second=int((gap>.5).sum()),max_gap_s=float(gap.max()),
                   blocks=len(groups),eligible_initial_plateaus=qualifying_starts,
                   longest_block_s=max(float(t[g[-1]]-t[g[0]]) for g in groups),
                   widest_block_height_m=max(float(np.ptp(p[g,2])) for g in groups),
                   legs=blocklegs,pairs=compare(t,p,blocklegs))
    return rows

def spot():
    rows=[]
    registry=read(SPOT/"registry.json")
    for name in M3ED:
        file=SPOT/"source"/f"{name}_pose_gt.h5"
        assert digest(file)==registry[name]["sha256"]
        with h5py.File(file) as f:
            t=f["ts"][:].astype(float)*1e-6
            p=np.linalg.inv(f["Ln_T_L0"][:])[:,:3,3]
        t-=t[0];early=int(np.searchsorted(t,3.));r=registry[name]
        assert max(np.diff(t))<=.2 and early==r["early"]
        z=p[:,2]-p[early,2]
        low=(np.linalg.norm(p-p[early],axis=1)<=1.5)&(abs(z)<=.35)
        hits=[];a=early
        while a+1<len(t):
            b=first(t,z,z>=3.3,a+1,1.5,.2)
            if b is None:break
            hits.append((a,b))
            a=first(t,z,low,b+1,1.)
            if a is None:break
            hits.append((b,a))
        fixed=[k for e in r["events"] for k in (e["high"],e["low"]) if k is not None]
        assert [b for _,b in hits]==fixed
        rows.append(dict(name=name,sha256=digest(file),poses=len(t),duration_s=float(t[-1]),z_span_m=float(np.ptp(z)),
                         max_gap_s=float(np.diff(t).max()),legs=hits,leg_times=[[float(t[i]),float(t[j])] for i,j in hits],
                         leg_signed_height_m=[float(z[j]-z[i]) for i,j in hits],pairs=compare(t,p,hits)))
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=Path("/tmp/semantic-grandtour-future"))
    ap.add_argument("--output",type=Path,default=HERE/"screen.json");arg=ap.parse_args()
    result=dict(grandtour=grand(arg.cache),m3ed=spot())
    arg.output.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
