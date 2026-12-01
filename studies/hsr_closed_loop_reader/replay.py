"""Replay acquisition, blind reporting, memory update, and the subsequent real dated view."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from broker import HERE,VISUAL,NativeBroker,load,put
sys.path.insert(0,str(VISUAL))
from rank import matrix,choose,minimum

ARMS=("scope","gone","dormant","fresh","one","position_only","appearance_only","all")
ORIGINAL=("fresh","one","all")

class Visual:
    """Gallery score cache indexes only already released point-cloud observations."""
    def __init__(self,gallery):
        self.gallery=gallery
        self.names=np.asarray([v["name"] for v in gallery])
        self.by_cloud={}

    def score(self,room,date,p,feature,template):
        key=(room,date,p)
        if key not in self.by_cloud:self.by_cloud[key]=matrix(feature,self.gallery)[2]
        other=self.by_cloud[key]
        old=matrix(feature,[template])[2][:,0]
        target=self.names==template["name"]
        positive=np.minimum(old,minimum(other,target));neg=minimum(other,~target)
        return positive+.30*np.maximum(0.,.15-(neg-positive))

    def pick(self,cache,room,date,template,cutoff):
        all_scores=[];origins=[];positions=[]
        for p in sorted(cache):
            feat=cache[p];num=len(feat["center"])
            if not num:continue
            all_scores.append(self.score(room,date,p,feat,template))
            positions.append(feat["center"])
            origins.extend((p,j) for j in range(num))
        if not origins:return None
        winner=choose(np.concatenate(all_scores),np.vstack(positions))
        idx,score,confidence=winner
        if cutoff is None or confidence>cutoff:return None
        plane,local=origins[idx];data=cache[plane]
        pick=dict(plane=plane,local=local,xy=data["center"][local].tolist(),
                  score=float(score),confidence=float(confidence))
        card=dict(name=template["name"],plane=plane,xy=pick["xy"],h=data["hist"][local].tolist(),s=data["shape"][local].tolist())
        return pick,card

def instance(room,old,cards,route,service,reader,cutoff,arm,skip=None):
    """The actor takes a dated-grant service and cannot inspect unfunded sensor content."""
    cards={c["name"]:c for c in cards};names=sorted(cards)
    original={n:[old,cards[n]["plane"],-1] for n in names}
    app={n:cards[n] for n in names};app_src={n:s.copy() for n,s in original.items()}
    route_src={n:s.copy() for n,s in original.items()};active=dict.fromkeys(names,True)
    dates=[]
    for lag in (1,2,3):
        date=old+lag;rawday=service(room,date)
        if lag>1 and arm in ORIGINAL:
            app=cards.copy();app_src={n:s.copy() for n,s in original.items()}
            route_src={n:s.copy() for n,s in original.items()}
        order={n:sorted(route,key=lambda p:(float(np.linalg.norm(route[p]-route[route_src[n][1]])),p)) for n in names}
        rows={n:dict(active=active[n],prior_plane=route_src[n][1],route_source=route_src[n],source=app_src[n],
                     asked=[],answer=None,pick=None,how=None,wrote=False) for n in names}
        accepted={}
        full=(arm=="all" and lag>1)
        for _ in range(1 if lag==1 or arm=="one" or full else 2):
            req={}
            if not full:
                for n in names:
                    if not active[n] or n in accepted:continue
                    next_p=next((p for p in order[n] if p not in rawday.spent),None)
                    if next_p is not None:
                        req[n]=next_p;rows[n]["asked"].append(next_p)
            survey=sorted(route) if full else []
            if not req and not survey:break
            rawday.purchase(req,survey)
            for n in names:
                if n in accepted or (arm=="gone" and not active[n]):continue
                choice=reader.pick(rawday.cache,room,date,app[n],cutoff)
                if choice:
                    pick,accepted[n]=choice
                    rows[n].update(pick=pick,answer="current",how="all" if full else "own" if req.get(n)==pick["plane"] else "peer")
        for n in names:
            row=rows[n]
            if n in accepted:
                s=[date,row["pick"]["plane"],row["pick"]["local"]]
                if arm not in ORIGINAL and skip!=(n,lag):
                    if arm!="position_only":app[n]=accepted[n];app_src[n]=s
                    if arm!="appearance_only":route_src[n]=s
                    row["wrote"]=True
                if arm=="dormant":active[n]=True
            else:
                row["answer"]="gone" if arm=="gone" and not active[n] else "open"
                if lag==1 and arm in ("dormant","gone"):active[n]=False
            row["next_source"]=app_src[n];row["next_route_source"]=route_src[n]
        dates.append(dict(visit=date,lag=lag,opened=sorted(rawday.spent),table_bytes=rawday.table_bytes,
                          pcd_bytes=sum(rawday.spent.values()),rounds=rawday.rounds,rows=rows))
    return dict(room=room,old=old,names=names,dates=dates)

def population(visual,work):
    dispatch=visual/"dispatch";rooms=sorted(x.name for x in dispatch.iterdir() if x.is_dir())
    frozen=load(VISUAL/"results.json")["calibration_cutoffs"]
    for room in rooms:
        gallery=[c for r in rooms if r!=room for c in load(visual/"library"/(r+".json"))]
        reader=Visual(gallery);cuts=frozen[room]["fused"]
        schedule=sorted(int(f.stem.split("_")[0]) for f in (dispatch/room).glob("*.json"))
        for old in schedule:
            if old+1 not in schedule or old+2 not in schedule:continue
            cards=load(dispatch/room/f"{old}_{old+1}.json")
            geo=load(work/"historical_directory"/room/(str(old)+".json"))
            yield room,old,cards,{int(p):np.array(v) for p,v in geo.items()},reader,cuts

def execute(work,visual,raw):
    broker=NativeBroker(work,raw);runs={};variants=[]
    for room,old,cards,route,reader,cuts in population(visual,work):
        for q in ("0.8","0.9"):
            for arm in ARMS:
                key=f"{q}|{arm}|{room}|{old}"
                runs[key]=instance(room,old,cards,route,broker.day,reader,cuts[q],arm)
        key=f"0.8|scope|{room}|{old}";base=runs[key]
        for d in base["dates"][:2]:
            for n,row in d["rows"].items():
                if row["wrote"]:
                    ep=instance(room,old,cards,route,broker.day,reader,cuts["0.8"],"scope",skip=(n,d["lag"]))
                    variants.append(dict(room=room,old=old,name=n,lag=d["lag"],baseline=key,episode=ep))
        print(room,old,len(runs),len(variants),broker.read_count,flush=True)
    assert len(runs)==176 # 11 common windows x 2 score cutoffs x 8 policies
    result=dict(runs=runs,interventions=variants)
    raw=json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return gzip.compress(raw,mtime=0)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("work",type=Path);ap.add_argument("visual",type=Path);ap.add_argument("geometry",type=Path)
    a=ap.parse_args();dest=a.work/"traces.json.gz";data=execute(a.work,a.visual,a.geometry)
    dest.write_bytes(data);print(sha256(data).hexdigest(),flush=True)
