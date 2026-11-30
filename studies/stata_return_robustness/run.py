"""Compare full persistence intervals under adversarial range registration errors."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
P=Path(__file__).resolve().parent
BASE=P.parent/"stata_floor_return"
sys.path.insert(0,str(BASE))
from audit import native_pose, centers_from_pose

ENVELOPES=[("nominal",0,0,0,0),("1cm",.01,0,0,0),("2cm",.02,.10,0,0),
           ("primary",.03,.25,0,0),("primary_range",.03,.25,.01,0),("primary_anchor",.03,.25,0,1),
           ("5cm",.05,.5,0,0),("5cm_anchor_range",.05,.5,.01,1)]
SENSOR=[("",.20,3,.25),("_radius15",.15,3,.25),("_radius25",.25,3,.25),
        ("_beams2",.20,2,.25),("_beams4",.20,4,.25),("_margin20",.20,3,.20),("_margin30",.20,3,.30)]
CONFIG={name+s[0]:(t,a,l,u,*s[1:]) for name,t,a,l,u in ENVELOPES
        for s in (SENSOR if name in ("nominal","primary") else SENSOR[:1])}


def finish_time(t, predicate):
    # Contiguous compatible scans and the registered [.5,1.5] s gap.
    if not predicate.any():
        return None
    edges=np.diff(np.r_[False,predicate,False].astype(np.int8))
    start=np.flatnonzero(edges==1);stop=np.flatnonzero(edges==-1)
    end=np.searchsorted(t,t[start]+500_000)
    good=end<stop
    if not good.any():
        return None
    j=np.flatnonzero(good)[0]
    assert t[end[j]]-t[start[j]]<=1_500_000
    return int(t[end[j]])


def temporal(t, flags, old):
    # Recorded conditions are certified when each allowed realization has a
    # receipt of v by g, and none can have an opposite receipt on or before g.
    possible={v:finish_time(t,(flags & bit)!=0) for v,bit in ((0,8),(1,2))}
    guaranteed={v:finish_time(t,(flags & bit)!=0) for v,bit in ((0,4),(1,1))}
    first=None
    for v,ti in guaranteed.items():
        other=possible[1-v]
        if ti is not None and (other is None or other>ti):
            assert first is None
            first=v
    exact=False
    if old is not None:
        i=np.searchsorted(t,old["start_us"]);j=np.searchsorted(t,old["end_us"])
        assert t[i]==old["start_us"] and t[j]==old["end_us"]
        exact=bool(np.all((flags[i:j+1] & (1 if old["value"] else 4))!=0))
    return dict(first=first, original_interval=exact, possible_receipt=possible,
                mandatory_receipt=guaranteed)


def worker(task):
    raw,binpath,registry,known=task
    name=registry['log'];parts=registry["parts"]
    paths=[raw/f"{name}_part{k}" for k in parts]
    tp=[native_pose(q.with_suffix(".poses")) for q in paths]
    ids,centers=centers_from_pose(*tp[0])
    out=[]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir)
        with (tmp/"sites").open("w") as f:
            for j,(x,y) in enumerate(centers):
                tick,rad=ids[j//4]
                print(repr(x.item()),repr(y.item()),rad,tick,file=f)
        (tmp/"config").write_text("".join(" ".join(map(str,x))+"\n" for x in CONFIG.values()))
        stores=[]
        for phase,path in enumerate(paths):
            output=tmp/f"state{phase}"
            subprocess.run([str(binpath),str(path.with_suffix(".poses")),str(path.with_suffix(".scans")),
                            str(tmp/"sites"),str(tmp/"config"),str(output),str(phase)],check=True)
            stores.append(np.fromfile(output,dtype=np.uint8).reshape(len(tp[phase][0]),len(CONFIG),40))
        for i,xy in enumerate(centers):
            job=i//4;direction=i%4
            old=[known["jobs"][job][p][direction] for p in ("outbound","returning")]
            record=dict(log=name,anchor_index=job//2,placement_m=ids[job][1],direction=direction,
                        nominal=[o["value"] if o else None for o in old],configs={})
            if all(old):
                end_pose=[pose[np.searchsorted(t,o["end_us"])] for (t,pose),o in zip(tp,old)]
                a,b=[pose[:2]-xy for pose in end_pose]
                den=np.linalg.norm(a)*np.linalg.norm(b)
                record["viewpoint"]=dict(sensor_baseline_m=float(np.linalg.norm(a-b)),
                    view_angle_deg=float(np.rad2deg(np.arccos(np.clip((a@b)/den,-1,1)))) if den>1e-12 else None,
                    target_ranges_m=[float(np.linalg.norm(a)),float(np.linalg.norm(b))])
            for k,c in enumerate(CONFIG):
                pair=[]
                for phase in range(2):
                    t=tp[phase][0];keep=abs(t-ids[job][0])<=2_000_000 if phase==0 else slice(None)
                    flags=stores[phase][keep,k,i]
                    assert not np.any(((flags&1)>0)&((flags&2)==0))
                    assert not np.any(((flags&4)>0)&((flags&8)==0))
                    pair.append(temporal(t[keep],flags,old[phase]))
                record["configs"][c]=pair
            for phase,res in enumerate(record["configs"]["nominal"]):
                assert res['first']==record['nominal'][phase]
                assert res['original_interval']==(old[phase] is not None)
                if old[phase]:
                    assert res['mandatory_receipt'][old[phase]['value']]==old[phase]['end_us']
            out.append(record)
    return out


def summarize(rows):
    out={}
    for cfg in CONFIG:
        table=Counter()
        for r in rows:
            nominal=r["nominal"]
            stratum="single_or_unknown" if None in nominal else ("agree" if nominal[0]==nominal[1] else "opposite")
            a,b=r["configs"][cfg];first=[a["first"],b["first"]]
            key="unresolved" if None in first else ("agree" if first[0]==first[1] else "opposite")
            table[stratum+"__"+key]+=1
            table["initial_first"]+=int(first[0] is not None)
            table["return_first"]+=int(first[1] is not None)
            table["same_original_intervals__"+stratum]+=int(a["original_interval"] and b["original_interval"])
        out[cfg]=dict(table)
    return out


def main():
    par=argparse.ArgumentParser()
    par.add_argument("--raw",type=Path,default=Path("/tmp/semantic-stata-return"))
    par.add_argument("--out",type=Path,default=P)
    args=par.parse_args()
    manifest=json.loads((P/"freeze.json").read_text())
    for f,d in manifest["files"].items():
        assert hashlib.sha256((P/f).read_bytes()).hexdigest()==d
    for f in json.loads((BASE/"sources.json").read_text()):
        assert hashlib.sha256((args.raw/f["file"]).read_bytes()).hexdigest()==f["sha256"]
    registry=[r for r in json.loads((BASE/"registry.json").read_text()) if r["eligible"]]
    original={x["log"]:x for x in json.loads((BASE/"receipts_0.20.json").read_text())}
    with tempfile.TemporaryDirectory() as tmpdir:
        binary=Path(tmpdir)/"beam_bounds"
        subprocess.run(['g++','-std=c++17','-O3',P/'beam_bounds.cpp','-o',binary],check=True)
        with ProcessPoolExecutor(max_workers=7) as pool:
            by_route=list(pool.map(worker,[(args.raw,binary,r,original[r['log']]) for r in registry]))
    rows=[a for rr in by_route for a in rr]
    assert len(rows)==280
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"fields.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
    (args.out/"results.json").write_text(json.dumps(summarize(rows),indent=2)+"\n")


if __name__=="__main__":
    main()
