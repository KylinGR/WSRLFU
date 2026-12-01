"""Rank anonymous proposals. Inputs exclude raw archive and evaluation files."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(path.read_bytes())

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def matrix(features,cards):
    colors=np.asarray([x["h"] for x in cards]);shape=np.asarray([x["s"] for x in cards])
    if not len(cards):
        empty=np.empty((len(features["center"]),0));return empty,empty,empty
    c=np.sqrt(np.maximum(0.,1.-np.clip(features["hist"]@colors.T,0.,1.)))
    logdiff=np.abs(np.log((features["shape"][:,None,:]+.02)/(shape[None,:,:]+.02)))
    s=np.minimum(logdiff/np.log(3.),1.).mean(axis=2)
    return c,s,.65*c+.35*s

def choose(scores,center):
    if not len(scores):return None
    idx=int(np.argmin(scores))
    different=np.linalg.norm(center-center[idx],axis=1)>=.10
    gap=float(np.min(scores[different])-scores[idx]) if np.any(different) else .15
    return [idx,float(scores[idx]),float(scores[idx]+.20*max(0.,.15-gap))]

def minimum(values,where):
    return np.min(values[:,where],axis=1) if np.any(where) else np.full(len(values),float("inf"))

def run_fold(outer,test,dispatch,candidates,lib,library_rooms):
    assert outer not in library_rooms and test not in library_rooms
    gallery=[x for room in library_rooms for x in load(lib/(room+".json"))]
    names=np.array([a["name"] for a in gallery])
    outputs=[]
    for f in sorted((dispatch/test).glob("*.json")):
        old,now=map(int,f.stem.split("_"))
        assert old<now
        with np.load(candidates/test/f"scene{now}.npz") as archive:
            # Even the unlabeled point-index masks are unavailable to the selector.
            feat={k:archive[k] for k in ("center","hist","shape")}
        ct=feat["center"];ca,sh,fu=matrix(feat,gallery)
        for ticket in load(f):
            name=ticket["name"];py=np.asarray(ticket["xy"])
            old_c,old_s,old_f=[x[:,0] for x in matrix(feat,[ticket])]
            positive=names==name
            color=np.minimum(old_c,minimum(ca,positive))
            shape=np.minimum(old_s,minimum(sh,positive))
            gal=minimum(fu,positive);fused=np.minimum(old_f,gal)
            neg=minimum(fu,~positive)
            score=fused+.30*np.maximum(0.,.15-(neg-fused))
            table={k:choose(s,ct) for k,s in (
                ("nearest",np.linalg.norm(ct-py,axis=1)),("color",color),("shape",shape),
                ("fused_plain",fused),("fused",score),("previous_only",old_f))}
            table["library_only"]=choose(gal+.30*np.maximum(0.,.15-(neg-gal)),ct) if positive.any() else None
            outputs.append(dict(room=test,old=old,now=now,name=name,seen=bool(positive.any()),
                                proposals=len(ct),rank=table))
    return outputs


def run(dispatch,candidates,lib,out,outer=None):
    rooms=sorted(p.name for p in dispatch.iterdir() if p.is_dir())
    digests={}
    for outer in [outer] if outer else rooms:
        assert outer in rooms
        dest=out/outer
        for test in rooms:
            keep=[r for r in rooms if r not in {outer,test}]
            rows=run_fold(outer,test,dispatch,candidates,lib,keep)
            key="heldout" if outer==test else "calibration_"+test
            file=dest/(key+".json");digests[f"{outer}/{key}"]=save(file,rows)
    return digests

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("dispatch","candidates","library","out"):ap.add_argument(k,type=Path)
    ap.add_argument("--outer");a=ap.parse_args();h=run(a.dispatch,a.candidates,a.library,a.out,a.outer)
    save(a.out/("sha256_"+(a.outer or "all")+".json"),h)
