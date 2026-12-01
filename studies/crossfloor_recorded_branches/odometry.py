"""Read all three official DLIO map archives and reconstruct registered alternatives."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import tarfile

import numpy as np
from screen import HERE, CANDIDATES, compare, legs, read, digest, zarr
from native_check import array, gaps, track, independent_pairs


def source_file(path):
    with tarfile.open(path) as tar:
        storage={m.name:tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
        group=zarr.open_group(storage,path="dlio_map_odometry",mode="r")
        assert group.attrs["frame_id"]=="dlio_map"
        t=group["timestamp"][:];p=group["pose_pos"][:]
        np.testing.assert_array_equal(t,array(tar,"dlio_map_odometry/timestamp"))
        np.testing.assert_array_equal(p,array(tar,"dlio_map_odometry/pose_pos"))
    assert np.isfinite(t).all() and np.isfinite(p).all() and len(p)==len(t)
    unique=np.r_[True,np.diff(t)>0]
    assert (np.diff(t)>=0).all()
    return t[unique],p[unique],len(t)


def window_legs(t,p):
    span=int(np.floor((t[-1]-t[0])/2))+1
    ids=[]
    for n in range(span):
        start=t[0]+n*2;lower,upper=np.searchsorted(t,[start,start+2])
        if upper<=lower or t[upper-1]-t[lower]<1.8 or np.ptp(p[lower:upper,2])>.20:continue
        i=lower+np.argmin(abs(t[lower:upper]-(start+1.)))
        ids.append(int(i))
    found=set()
    for n,a in enumerate(ids):
        for k in range(n+1,len(ids)):
            b=ids[k]
            if abs(p[b,2]-p[a,2])>=2.4:
                start=next(i for i in reversed(ids[n:k]) if abs(p[i,2]-p[a,2])<=.35)
                found.add((start,b));break
    return ids,sorted(found)


def independent_windows(t,p):
    bins=np.floor((t-t[0])/2).astype(int)
    eligible=[]
    for n in np.unique(bins):
        indices=np.flatnonzero(bins==n)
        if t[indices[-1]]-t[indices[0]]<1.8:continue
        if max(p[indices,2])-min(p[indices,2])>.2:continue
        mid=int(min(indices,key=lambda i:abs(t[i]-t[0]-(2*int(n)+1))))
        eligible.append(mid)
    boundaries=[]
    for x,i in enumerate(eligible):
        dests=np.flatnonzero(np.abs(p[eligible[x+1:],2]-p[i,2])>=2.4)
        if len(dests):
            y=x+int(dests[0])+1
            near=np.flatnonzero(np.abs(p[eligible[x:y],2]-p[i,2])<=.35)
            boundaries.append((eligible[x+int(near[-1])],eligible[y]))
    return eligible,sorted(set(boundaries))


def analyze(t,p):
    starts=[]; scanned=[];continuous=list(gaps(t,.5)); windows=0
    for beg,end in continuous:
        ts,ps=t[beg:end],p[beg:end];k=np.searchsorted(ts,ts[0]+2.)
        if k<len(ts) and np.ptp(ps[:k+1,2])<=.35:
            ref=np.median(ps[:k+1],axis=0)
            for sign in (-1,1):
                original=legs(ts,ps,k,ref,sign,2.4)
                assert original==track(ts,ps,int(k),ref,"dlio",sign)
                starts.extend((int(beg+i),int(beg+j)) for i,j in original)
        ids,found=window_legs(ts,ps)
        check_ids,check_found=independent_windows(ts,ps)
        assert ids==check_ids and found==check_found
        windows+=len(ids);scanned.extend((int(beg+i),int(beg+j)) for i,j in found)
    result={"registered_stable_windows":windows}
    for key,li in (("from_first_plateau",starts),("from_all_windows",scanned)):
        unique=sorted(set(li)); rows=compare(t,p,unique)
        reference=independent_pairs(p,unique)
        same=[x for x in rows if x["same_direction"]]
        assert len(reference)==len(same)
        for left,right in zip(reference,same):
            assert left["intervals"]==right["intervals"]
            np.testing.assert_allclose(left["xy"],right["endpoint_xy_m"],rtol=0,atol=1e-7)
            np.testing.assert_allclose(left["z"],right["endpoint_z_m"],rtol=0,atol=1e-7)
            if left["within_gates"]:
                assert [(None if v is None else round(v,7)) for v in left["midband_distance_m"]]==[
                       (None if v is None else round(v,7)) for v in right["middle_band_min_xy_m"]]
        result[key]=dict(legs=[dict(start=i,end=j,elapsed_s=float(t[j]-t[i]),signed_height_m=float(p[j,2]-p[i,2])) for i,j in unique],
                         all_disjoint_pairs=len(rows),same_direction=len(same),matched_endpoints=sum("split" in x for x in same),
                         separated_at={str(k):sum(x.get("split",{}).get(str(k),False) for x in same) for k in (.75,1.5,2.)},
                         same_direction_pairs=same)
    return result

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--cache",type=Path,default=Path("/tmp/crossfloor-grandtour-dlio"))
    arg.add_argument("--catalog",type=Path,default=Path("/tmp/semantic-grandtour-future/publisher.json"))
    args=arg.parse_args();catalog={r["rfilename"]:r for r in read(args.catalog)["siblings"]}
    results={}
    for id in CANDIDATES:
        path=args.cache/(id+".tar");item=catalog[id+"/data/dlio_map_odometry.tar"]
        assert digest(path)==item["lfs"]["sha256"] and path.stat().st_size==item["size"]
        t,p,n=source_file(path)
        result=analyze(t,p);result.update(raw_rows=n,unique_times=len(t),seconds=float(t[-1]-t[0]),
            max_gap_s=float(np.diff(t).max()),gaps_gt_half_second=int((np.diff(t)>.5).sum()),
            height_range_m=float(np.ptp(p[:,2])),source_sha256=digest(path),source_bytes=path.stat().st_size)
        results[id]=result
        print(id,n,{k:{n:v for n,v in result[k].items() if n not in ("legs","same_direction_pairs")} for k in ("from_first_plateau","from_all_windows")},flush=True)
    (HERE/"odometry_results.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
