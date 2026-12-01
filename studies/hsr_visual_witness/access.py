"""Create an annotation-free current geometry directory, and materialize dated query cards.

Current target truth is written to a separate evaluator directory. It is never a
selector input. The original archive must match the publisher's full MD5.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from matplotlib.colors import rgb_to_hsv
from geometry import above,features,load_pcd,planes

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")

def prepare(archive,work,reuse_geometry=False):
    md5=hashlib.md5()
    with archive.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):md5.update(block)
    assert md5.hexdigest()=="76b5f6e899fe30d2d7830507e6d05410"
    with ZipFile(archive) as z:
        tables=sorted(m for m in z.namelist() if m.endswith("/table.txt"))
        assert len(tables)==26
        # Transfer exactly two public input types. No label filenames or masks travel here.
        for member in z.namelist():
            if not member.endswith(("/table.txt",".pcd")):continue
            dest=work/"current_geometry"/member
            if reuse_geometry:
                assert dest.exists() and dest.stat().st_size==z.getinfo(member).file_size
            else:
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(member))
        print("Blind current source ready",flush=True)
        roomvis=defaultdict(dict)
        for tab in tables:
            room,scene=tab.split("/")[:2];v=int(scene[5:]);schema=planes(z.read(tab));known=defaultdict(list)
            masks={};rows=[]
            for pc in sorted(m for m in z.namelist() if m.startswith(f"{room}/{scene}/planes/") and m.endswith(".pcd")):
                gt=pc[:-4]+"_GT.anno"
                if gt not in z.namelist():continue
                pi=int(pc.split("/")[-2]);xyz,rgb=load_pcd(z.read(pc))
                for line in z.read(gt).decode().splitlines():
                    tokens=line.split()
                    if not tokens:continue
                    flag=[x for x in tokens if x.lower() in ("false","true")]
                    assert len(flag)==1
                    if flag[0].lower()=="true":continue
                    name=tokens[0];ix=np.unique([int(x) for x in tokens[1:] if x!=flag[0]])
                    ix=ix[np.isfinite(xyz[ix]).all(axis=1)]
                    if len(ix)<32:continue
                    p=xyz[ix];hsv=rgb_to_hsv(rgb[ix].astype(float)/255)
                    ct,hist,extent=features(p,hsv,above(p,schema[pi]))
                    rec={"name":name,"n":len(ix),"plane":pi,"xy":ct.tolist(),"h":hist.tolist(),"s":extent.tolist()}
                    known[name].append(rec)
                    key=f"m{len(rows)}";rows.append({"name":name,"p":pi,"xy":ct.tolist(),"key":key})
                    masks[key]=ix.astype(np.int32)
            ev=work/"evaluation"/room;ev.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(ev/(scene+".npz"),**masks);dump(ev/(scene+".json"),rows)
            roomvis[room][v]=known
        for room,vis in roomvis.items():
            ordered=sorted(vis);library=[]
            for v in ordered:
                library.extend(y for entries in vis[v].values() for y in entries)
            dump(work/"library"/(room+".json"),library)
            for prev,cur in zip(ordered,ordered[1:]):
                rows=[]
                for name,entries in sorted(vis[prev].items()):
                    e=sorted(entries,key=lambda x:(-x["n"],x["plane"]))[0]
                    assert all(np.linalg.norm(np.subtract(y["xy"],e["xy"]))<=.05 for y in entries)
                    rows.append(e)
                dump(work/"dispatch"/room/f"{prev}_{cur}.json",rows)
    print("Dated cards and isolated evaluator masks ready",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("work",type=Path)
    p.add_argument("--reuse-geometry",action="store_true");a=p.parse_args();prepare(a.archive,a.work,a.reuse_geometry)
