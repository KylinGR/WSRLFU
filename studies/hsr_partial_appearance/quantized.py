"""Bound semantic decisions using a quantized historical card, with optional exact refinement."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np
from run import NativeBroker,population,instance,choose,minimum,matrix,public_decision,compare
from score import Scorer
from partial import definite,scores

def wire(arr):
    data=np.asarray(arr,dtype="<f8").tobytes()
    return 1+min(len(data),len(zlib.compress(data,6)))

def pack(q,b):
    shifts=np.arange(b-1,-1,-1)
    return np.packbits(((q[:,None]>>shifts)&1).ravel()).tobytes()

def unpack(payload,b):
    n=77*b
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8))[:n].reshape(-1,b)
    return (bits*(1<<np.arange(b-1,-1,-1))).sum(axis=1)


class Reader:
    def __init__(self, gallery,b,mode):
        self.gallery=gallery;self.names=np.array([g["name"] for g in gallery])
        self.bits=b;self.levels=(1<<b)-1;self.mode=mode
        self.cache={};self.registered={};self.full_archive={};self.fetched={};self.wire={}
        self.seen=set();self.count=Counter();self.seals=[]
        self.charge=Counter()

    def header(self,key,card):
        hist=np.asarray(card["h"],dtype=float)
        q=np.clip(np.rint(hist*self.levels),0,self.levels).astype("u1")
        residue=float(np.linalg.norm(hist-q/self.levels));payload=pack(q,self.bits)
        assert np.array_equal(unpack(payload,self.bits),q)
        self.wire[key]=wire(hist)
        if self.mode=="reopen":self.full_archive[key]=hist.copy()
        self.registered[key]=len(payload)+(0 if self.mode=="approx" else 8)
        return dict(source=key,name=card["name"],s=card["s"],xy=card["xy"],plane=card["plane"],
                    payload=payload,radius=residue if self.mode!="approx" else None)

    def pick(self,cache,room,date,card,cut):
        keys=[p for p in sorted(cache) if len(cache[p]["center"])]
        if cut is None or not keys:return None
        key=card["source"];match=self.names==card["name"]
        f=[];xy=[];s=[];gp=[];gn=[];loc=[]
        for p in keys:
            feat=cache[p];ck=(room,date,p)
            if ck not in self.cache:self.cache[ck]=matrix(feat,self.gallery)[2]
            gal=self.cache[ck];gp.append(minimum(gal,match));gn.append(minimum(gal,~match))
            xy.append(feat["center"]);s.append(feat["shape"]);f.append(feat["hist"])
            loc.extend((p,j) for j in range(len(feat["center"])))
        x=np.concatenate(f);centers=np.concatenate(xy);pos=np.concatenate(gp);neg=np.concatenate(gn)
        shape=np.minimum(np.abs(np.log((np.concatenate(s)+.02)/(np.asarray(card["s"])+.02)))/np.log(3),1).mean(axis=1)
        if key not in self.seen:
            self.charge["header_wire"]+=self.registered[key]
            self.charge["eager_wire_matched_history"]+=self.wire[key]
            self.seen.add(key)
        coarse=unpack(card["payload"],self.bits)/self.levels
        dot=x@coarse;idx=None;exact=False
        if key in self.fetched:
            dot=x@self.fetched[key];exact=True
        elif self.mode!="approx":
            width=.5/self.levels
            lo=x@np.maximum(0,coarse-width);hi=x@np.minimum(1,coarse+width)
            n=float(np.linalg.norm(coarse));radius=card["radius"]
            if n>0:
                c=np.clip((1+n*n-radius*radius)/(2*n),-1,1)
                v=np.clip(dot/n,-1,1)
                spread=np.sqrt(np.maximum(0,1-c*c)*np.maximum(0,1-v*v))
                lo=np.maximum(lo,c*v-spread);hi=np.minimum(hi,c*v+spread)
            low=scores(np.minimum(1,hi+1e-8),shape,pos,neg)
            high=scores(np.maximum(0,lo-1e-8),shape,pos,neg)
            idx=definite(low,high,centers,cut)
            if idx is None:
                if self.mode=="permanent":
                    idx=-1;self.count["ambiguous_open"]+=1
                else:
                    self.fetched[key]=self.full_archive[key].copy()
                    self.charge["fine_wire"]+=self.wire[key]
                    dot=x@self.fetched[key];exact=True
            else:self.count["certified_without_refinement"]+=1
        if idx is None:
            score=scores(dot,shape,pos,neg);j,_,conf=choose(score,centers)
            idx=j if conf<=cut else -1
        self.count["exact_decisions"]+=exact;self.count["calls"]+=1
        self.seals.append((key,int(idx),exact))
        if idx<0:return None
        p,j=loc[idx];feat=cache[p]
        pick=dict(plane=p,local=j,xy=centers[idx].tolist(),score=None,confidence=None)
        new=dict(name=card["name"],plane=p,xy=pick["xy"],s=feat["shape"][j].tolist(),h=feat["hist"][j])
        return pick,self.header(f"{room}/{date}/{p}/{j}",new)

    def costs(self):
        c=Counter(self.count);c.update(self.charge)
        c.update(registered=len(self.registered),templates_consulted=len(self.seen),templates_reopened=len(self.fetched),
                 compressed_full_wire_registered=sum(self.wire.values()),stored_bytes=sum(self.registered.values())+
                 (sum(self.wire.values()) if self.mode=="reopen" else 0))
        c["actual_wire_bytes"]=c["header_wire"]+c["fine_wire"]
        return c


def execute(a):
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"];broker=NativeBroker(a.work,a.geometry)
    runs={}
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        for q in ("0.8","0.9"):
            for b in (1,2,4,8):
                for mode in ("reopen","permanent","approx"):
                    reader=Reader(classic.gallery,b,mode)
                    templates=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                    ep=instance(room,old,templates,route,broker.day,reader,cuts[q],"scope")
                    baseline=public_decision(refs[f"{q}|scope|{room}|{old}"])
                    if mode=="reopen":assert baseline==public_decision(ep)
                    if mode!="reopen":assert not reader.full_archive
                    runs[f"{q}/{b}/{mode}/{room}/{old}"]=dict(run=ep,cost=reader.costs(),decisions=reader.seals,
                                                                changes=compare(baseline,public_decision(ep)))
        print(room,old,len(runs),flush=True)
    a.trace.write_bytes(gzip.compress(json.dumps(runs,sort_keys=True,separators=(",",":")).encode(),mtime=0))


def evaluate(a):
    runs=json.loads(gzip.decompress(a.trace.read_bytes()));scorer=Scorer(a.visual)
    overall=defaultdict(Counter);regional=defaultdict(lambda:defaultdict(Counter))
    for k,data in runs.items():
        q,b,mode,room,old=k.split("/");key=f"{q}/{b}/{mode}"
        c=Counter(data["cost"]);c.update(data["changes"])
        for day in data["run"]["dates"][1:]:
            c["followup_surfaces"]+=len(day["opened"])
            for n,r in day["rows"].items():
                c[scorer.adjudicate(room,day["visit"],n,r)[0]]+=1
        overall[key].update(c);regional[room][key].update(c)
    assert len(runs)==264
    a.out.write_text(json.dumps(dict(arms=overall,by_room=regional,trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")
    for k,v in sorted(overall.items()):
        if k.startswith("0.8/"):print(k,*[v[z] for z in ("actual_wire_bytes","eager_wire_matched_history","templates_reopened","different_report","correct","different_name","unsupported","followup_surfaces")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);c=p.add_subparsers(required=True)
    e=c.add_parser("acquire");e.set_defaults(action=execute)
    for n in ("work","visual","geometry","prior","trace"):e.add_argument(n,type=Path)
    e=c.add_parser("score");e.set_defaults(action=evaluate)
    for n in ("visual","trace","out"):e.add_argument(n,type=Path)
    a=p.parse_args();a.action(a)
