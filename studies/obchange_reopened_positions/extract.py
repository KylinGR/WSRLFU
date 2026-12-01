"""Read the original full ObChange ZIP. Reproduce dated, named point observations."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
MD5 = "76b5f6e899fe30d2d7830507e6d05410"
def checksum(path):
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**23), b""):
            md5.update(block)
    return md5.hexdigest()

def xyz(z, path):
    raw = z.read(path)
    loc = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    header = dict(line.split(" ", 1) for line in raw[:loc].decode().splitlines() if " " in line and not line.startswith("#"))
    names = header["FIELDS"].split()
    if names[:3]!=["x","y","z"] or len(set(header["SIZE"].split()))!=1 or set(header["SIZE"].split())!={"4"} or set(header["COUNT"].split())!={"1"}:
        raise ValueError(header)
    n = int(header["POINTS"]) * len(names)
    end = loc + 4 * n
    # Some publisher PCDs have zero bytes after the declared point payload.
    if len(raw) < end or any(raw[end:]):
        raise ValueError(f"Truncated or unexpected PCD trailer: {path}")
    a = np.frombuffer(raw, dtype="<f4", offset=loc, count=n).reshape(int(header["POINTS"]), len(names))
    return a[:,:3]

def table_centers(raw):
    text = raw.decode()
    pattern = r"center:\s+x:\s*([^\s]+)\s+y:\s*([^\s]+)\s+z:\s*([^\s]+)\s+height:\s*([^\s]+)"
    return [list(map(float,c)) for c in re.findall(pattern,text)]

def parse_labels(raw):
    rows = []
    for s in raw.decode().splitlines():
        fields=s.split()
        if not fields:continue
        flags = [i for i, token in enumerate(fields[1:], 1) if token.lower() in ("true", "false")]
        if len(flags) != 1:
            raise ValueError("Missing or ambiguous floor field")
        flag = flags[0]
        indices = fields[1:flag] + fields[flag+1:]
        rows.append((fields[0], np.asarray(indices, dtype=int), fields[flag].lower()=="true"))
    return rows

def inspect_archive(path):
    md5=checksum(path)
    if md5!=MD5:raise ValueError("ObChange.zip does not match publisher MD5")
    product={}; counts=defaultdict(int); patch={}
    with ZipFile(path) as z:
        cache={k.filename:k for k in z.infolist()}
        names=sorted(k for k in cache if k.endswith("/table.txt"))
        for table in names:
            room,visit=table.split("/")[:2]; visitno=int(visit.removeprefix("scene"))
            centers=table_centers(z.read(table))
            leading=f"{room}/{visit}/planes/"
            pcs=sorted((k for k in cache if k.startswith(leading) and k.endswith(".pcd")),key=lambda k:int(k.split("/")[-2]))
            item={"room":room,"visit":visitno,"planes":{},"table_compressed_bytes":cache[table].compress_size}
            for pc in pcs:
                pnum=int(pc.split("/")[-2]); arr=xyz(z,pc); finite=np.isfinite(arr).all(axis=1); points=arr[finite]
                lo=np.nextafter(points[:,:2].min(axis=0).astype(float),-np.inf)
                hi=np.nextafter(points[:,:2].max(axis=0).astype(float),np.inf)
                gt=pc[:-4]+"_GT.anno"; simple=pc[:-4]+".anno"
                surface={"box":[*lo,*hi],"table":centers[pnum],"npoints":int(len(arr)),
                         "bundle_bytes":cache[pc].compress_size+(cache[gt].compress_size if gt in cache else 0),
                         "members":[pc]+([gt] if gt in cache else []),"receipts":[]}
                for name,idx,onfloor in parse_labels(z.read(gt) if gt in cache else b""):
                    counts["named_lines"]+=1
                    if onfloor:counts["floor_flag"]+=1;continue
                    if len(idx) and (idx.min()<0 or idx.max()>=len(arr)):raise ValueError("Index out of bounds")
                    pieces=arr[np.unique(idx)].astype(float);pieces=pieces[np.isfinite(pieces).all(axis=1)]
                    rec={"name":name,"n":len(pieces),"plane":pnum,"xy":None,"old_raised":False}
                    if len(pieces)>=32:
                        xy=np.median(pieces[:,:2],axis=0)
                        near=(np.abs(pieces[:,:2]-xy)<=.01).all(axis=1)
                        rec.update(xy=xy.tolist(),old_raised=bool(np.any(pieces[near,2]>centers[pnum][3]+.035)))
                    surface["receipts"].append(rec)
                item["planes"][str(pnum)]=surface
            product[f"{room}/{visitno}"]=item
        # Geometric-only measurement: current GT names/indices are never queried in this function.
        for room in sorted({j["room"] for j in product.values()}):
            ordered=sorted([j for j in product.values() if j["room"]==room],key=lambda j:j["visit"])
            for old,cur in zip(ordered,ordered[1:]):
                candidates=group_names(old)
                todo=defaultdict(list); result={}
                for name,ents in candidates.items():
                    best,ambig=representative(ents)
                    if best is None or ambig:
                        result[name]={"state":"weak_or_ambiguous_old"};continue
                    ref=old["planes"][str(best["plane"])]["table"]
                    ordered_planes=sorted((math.dist(ref[:3],v["table"][:3]),int(p),v) for p,v in cur["planes"].items())
                    distance,idx,matched=ordered_planes[0]
                    if distance>.25 or abs(ref[3]-matched["table"][3])>.035:
                        result[name]={"state":"unmatched_geometry","center_gap":distance};continue
                    if not best["old_raised"]:
                        result[name]={"state":"prior_center_height_unwitnessed","center_gap":distance};continue
                    todo[idx].append((name,best["xy"],distance))
                for idx,rows in todo.items():
                    plane=cur["planes"][str(idx)]
                    data=xyz(z,plane["members"][0]);zplane=plane["table"][3]
                    low=data[np.isfinite(data).all(axis=1)&(np.abs(data[:,2]-zplane)<=.015),:2].astype(float)
                    for name,q,gap in rows:
                        cells=[]
                        for off in [[0,0],[.02,0],[-.02,0],[0,.02],[0,-.02]]:
                            ctr=np.array(q)+off;grid=np.floor((low-ctr+.03)/.02).astype(int)
                            grid=grid[((grid>=0)&(grid<3)).all(axis=1)]
                            counts_grid=np.bincount(grid[:,0]*3+grid[:,1],minlength=9)
                            cells.append(counts_grid.tolist())
                        result[name]={"state":"measured","now_plane":idx,"center_gap":gap,"cell_counts":cells}
                patch[f'{room}/{old["visit"]}/{cur["visit"]}']=result
    return {"md5":md5,"source_bytes":path.stat().st_size,"counts":dict(counts),"visits":product,"geometric_checks":patch}

def group_names(v):
    result=defaultdict(list)
    for s in v["planes"].values():
        for e in s["receipts"]:result[e["name"]].append(e)
    return result

def representative(entries):
    valid=sorted((e for e in entries if e["xy"] is not None),key=lambda e:(-e["n"],e["plane"]))
    if not valid:return None,False
    ambiguous=any(math.dist(a["xy"],b["xy"])>.05 for i,a in enumerate(valid) for b in valid[i+1:])
    return valid[0],ambiguous

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("archive",type=Path);ap.add_argument("--output",type=Path,default=HERE/"observations.json")
    args=ap.parse_args();data=inspect_archive(args.archive);args.output.write_text(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
