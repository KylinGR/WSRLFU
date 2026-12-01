"""Rebuild cross-floor outputs from public originals and the v7.1 checkout's manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from subprocess import run
import sys
from urllib.request import Request,urlopen

import numpy as np
import fetch_odometry
import native_check
import odometry
import screen

HERE=Path(__file__).resolve().parent


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")


def fetch(path,url,checksum):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and screen.digest(path)==checksum:return
    for attempt in range(3):
        try:
            req=Request(url,headers={"User-Agent":"Mozilla/5.0"})
            with urlopen(req,timeout=100) as r:data=r.read()
            if hashlib.sha256(data).hexdigest()!=checksum:raise OSError(f"Checksum mismatch for {path.name}")
            path.write_bytes(data);return
        except OSError:
            if attempt==2:raise


def checked(path,expected):
    if json.loads(path.read_bytes())!=json.loads(json.dumps(expected)):
        raise ValueError(f"Numeric mismatch with frozen {path.name}")


def link(path,original):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.symlink_to(original.resolve(),target_is_directory=original.is_dir())


def build(a):
    spec=screen.read(HERE/"provider_spec.json");root=a.cache.resolve();root.mkdir(parents=True,exist_ok=True)
    staging=root/"input_layout";gt=a.grandtour_cache or root/"grandtour";dlio=a.dlio or root/"dlio"
    spot=a.spot_poses or root/"spot";go=a.go2_raw or root/"go2";stata=a.stata_raw or root/"stata"
    prior=a.prerequisite_root.resolve()/"studies"
    fetcher=prior/"field_receipt_opportunity/verified_fetch.py"
    if not fetcher.exists() or not (prior/"stata_floor_return/sources.json").exists():
        raise FileNotFoundError("Pass the root of the public patrol-v7.1.0 (or later) checkout to --prerequisite-root")
    previous=screen.read(prior/"field_receipt_opportunity/publisher_sources.json")
    def verified(v):
        if not v.get("verified_publisher_lfs"):return True
        name=v["mission"]+"/data/"+v["topic"]+".tar";f=gt/"archives"/name
        return f.is_file() and screen.digest(f)==v["sha256"] and (gt/"decoded"/v["mission"]/v["topic"]/".zgroup").exists()
    if not (gt/"publisher.json").exists() or not all(verified(v) for v in previous):
        run([sys.executable,str(fetcher),str(gt)],check=True,cwd=a.prerequisite_root)
    assert all(verified(v) for v in previous)
    catalog=gt/"publisher.json";fetch_odometry.fetch_all(catalog,dlio)
    mission_file=a.mission_catalog or root/"missions.json"
    fetch(mission_file,"https://grand-tour.leggedrobotics.com/data/missions.json",spec["missions_sha256"])
    link(staging/"quadruped_field/sources/missions.json",mission_file)
    link(staging/"field_receipt_opportunity/catalog.json",prior/"field_receipt_opportunity/catalog.json")
    link(staging/"stata_floor_return/registry.json",prior/"stata_floor_return/registry.json")
    m3=staging/"field_multifloor/natural_return";write(m3/"registry.json",spec["spot_prior_registry"])
    for name,x in spec["spot_prior_registry"].items():
        n=name+"_pose_gt.h5";f=spot/n
        fetch(f,f"https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/{name}/{n}",x["sha256"])
        link(m3/"source"/n,f)
    go_summary={}
    for n,x in spec["quadslam"].items():
        f=go/n;url=f"https://drive.usercontent.google.com/download?id={x['drive_file_id']}&export=download&confirm=t"
        fetch(f,url,x["sha256"])
        ary=np.loadtxt(f);dt=np.diff(ary[:,0])
        go_summary[n]=dict(samples=len(ary),max_gap_s=float(dt.max()),z_range_m=float(np.ptp(ary[:,3])),n_gaps_gt_1s=int((dt>1).sum()))
    write(staging/"field_multifloor/summary.json",go_summary)
    sources=screen.read(prior/"stata_floor_return/sources.json")
    def one(v):
        url="https://drive.usercontent.google.com/download?export=download&confirm=t&id="+v["public_drive_id"]
        fetch(stata/v["file"],url,v["sha256"])
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,sources))
    screen.STUDIES=staging;screen.SPOT=m3;native_check.STUDIES=staging
    cohort=dict(grandtour=screen.grand(gt),m3ed=screen.spot());checked(HERE/"screen.json",cohort)
    sourcecheck=native_check.main(json.loads(json.dumps(cohort)),gt,stata);checked(HERE/"native_checks.json",sourcecheck)
    catalog_entries={r["rfilename"]:r for r in screen.read(catalog)["siblings"]};out={}
    for mid in fetch_odometry.IDS:
        f=dlio/(mid+".tar");entry=catalog_entries[mid+"/data/dlio_map_odometry.tar"]
        assert screen.digest(f)==entry["lfs"]["sha256"]
        t,p,n=odometry.source_file(f);v=odometry.analyze(t,p)
        v.update(raw_rows=n,unique_times=len(t),seconds=float(t[-1]-t[0]),max_gap_s=float(np.diff(t).max()),
                 gaps_gt_half_second=int((np.diff(t)>.5).sum()),height_range_m=float(np.ptp(p[:,2])),
                 source_sha256=screen.digest(f),source_bytes=f.stat().st_size)
        out[mid]=v
    checked(HERE/"odometry_results.json",out)
    for name,result in (("screen",cohort),("native_checks",sourcecheck),("odometry_results",out)):
        write(root/"verified"/(name+".json"),result)
    print("Verified 49 catalog missions, three native DLIO archives, three M3ED files, two Go2 files, and 28 Stata files.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--prerequisite-root",type=Path,default=HERE.parents[1])
    for key in ("grandtour-cache","dlio","spot-poses","stata-raw","go2-raw","mission-catalog"):
        ap.add_argument("--"+key,type=Path)
    build(ap.parse_args())
