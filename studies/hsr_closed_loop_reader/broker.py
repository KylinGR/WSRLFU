"""Capability-scoped single-support observations built from the original HSR RGB points."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
VISUAL=HERE.parent/"hsr_visual_witness"
sys.path.insert(0,str(VISUAL))
from geometry import load_pcd,planes,proposals

def load(path):
    return json.loads(path.read_bytes())

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")

def source_index(archive,work,geometry):
    hasher=hashlib.md5()
    with archive.open("rb") as stream:
        for b in iter(lambda:stream.read(8<<20),b""):hasher.update(b)
    assert hasher.hexdigest()=="76b5f6e899fe30d2d7830507e6d05410"
    meta={};count=0
    with ZipFile(archive) as z:
        names=z.namelist()
        for member in sorted(m for m in names if m.endswith("/table.txt")):
            room,scene=member.split("/")[:2];v=int(scene[5:]);table=z.read(member);spec=planes(table);directory={}
            candidates=[m for m in names if m.startswith(f"{room}/{scene}/planes/") and m.endswith(".pcd")]
            for pc in candidates:
                num=int(pc.split("/")[-2]);center,height,normal,equations=spec[num]
                xyz_file=geometry/pc;raw=z.read(pc)
                if xyz_file.exists():
                    if hashlib.sha256(xyz_file.read_bytes()).digest()!=hashlib.sha256(raw).digest():raise ValueError(pc)
                else:
                    xyz_file.parent.mkdir(parents=True,exist_ok=True);xyz_file.write_bytes(raw)
                slot=f"{room}/{v}/{num}"
                put(work/"support_geometry"/(slot+".json"),[center.tolist(),height,normal.tolist(),equations.tolist()])
                meta[slot]=dict(member=pc,pcd_bytes=z.getinfo(pc).compress_size,pcd_sha256=hashlib.sha256(raw).hexdigest(),
                                table_bytes=z.getinfo(member).compress_size)
                directory[num]=center.tolist();count+=1
            put(work/"historical_directory"/room/(str(v)+".json"),directory)
    assert count==187
    put(work/"provider_metadata.json",meta)

class NativeBroker:
    """The controller sees the result of accept(grant) only, never this source catalogue."""
    def __init__(self,work,geometry,allowlist=None):
        self.root=work;self.geometry=geometry;self.manifest=load(work/"provider_metadata.json")
        self.cache={};self.allowlist=None if allowlist is None else frozenset(allowlist)
        self.read_count=0

    def day(self,room,date):
        return Day(self,room,date)

    def _read(self,room,date,p):
        key=f"{room}/{date}/{p}"
        if self.allowlist is not None and key not in self.allowlist:raise PermissionError(key)
        if key not in self.manifest:return None,dict(plane=p,pcd_bytes=0,pcd_sha256=None,candidate_count=0),0
        ref=self.manifest[key]
        # Open the granted real PCD even on a repeated replay. Expensive feature
        # extraction can use a cross-replay memo keyed by its verified bytes and support.
        raw=(self.geometry/ref["member"]).read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        if sha!=ref["pcd_sha256"]:raise ValueError(key)
        self.read_count+=1
        g=self.root/"support_geometry"/(key+".json")
        geom_blob=g.read_bytes();geom_digest=hashlib.sha256(geom_blob).digest()
        cache_key=(key,sha,geom_digest)
        if cache_key not in self.cache:
            center,height,normal,equations=json.loads(geom_blob)
            spec=(np.array(center),height,np.array(normal),np.array(equations))
            xyz,rgb=load_pcd(raw)
            pieces=proposals(xyz,rgb,spec)
            self.cache[cache_key]=dict(center=np.array([x[1] for x in pieces]).reshape(-1,2),
                            hist=np.array([x[2] for x in pieces]).reshape(-1,77),
                            shape=np.array([x[3] for x in pieces]).reshape(-1,4))
        visible=self.cache[cache_key]
        actual=dict(plane=p,pcd_sha256=sha,pcd_bytes=ref["pcd_bytes"],candidate_count=len(visible["center"]))
        return visible,actual,ref["table_bytes"]

class Day:
    def __init__(self,broker,room,date):
        self.broker=broker;self.room=room;self.date=date
        self.cache={};self.spent={};self.table_bytes=0;self.rounds=[]

    def purchase(self,requests,survey=()):
        granted=sorted(set(requests.values()).union(survey))
        if any(p in self.spent for p in granted):raise ValueError("Duplicate dated charge")
        actual=[]
        for p in granted:
            obs,stamp,b=self.broker._read(self.room,self.date,p)
            if obs is not None:self.cache[p]=obs
            self.spent[p]=stamp["pcd_bytes"]
            actual.append(stamp);self.table_bytes=max(self.table_bytes,b)
        self.rounds.append(dict(requests=dict(requests),survey=list(survey),grants=granted,actual=actual))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("archive",type=Path);ap.add_argument("work",type=Path)
    ap.add_argument("geometry",type=Path);a=ap.parse_args();source_index(a.archive,a.work,a.geometry)
