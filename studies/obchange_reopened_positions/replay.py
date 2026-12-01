"""Two follow-up contracts after the same actually recorded named observation."""
import argparse
import itertools
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
from extract import HERE,group_names,representative

def label(d,e):
    return "large" if d-e>=.25 else "small" if d+e<.25 else "borderline"

def interval(b,q):
    lx,ly,hx,hy=b
    lo=math.hypot(max(lx-q[0],0,q[0]-hx),max(ly-q[1],0,q[1]-hy))
    hi=math.hypot(max(abs(lx-q[0]),abs(hx-q[0])),max(abs(ly-q[1]),abs(hy-q[1])))
    return lo,hi

def segment_distance(q,a,b):
    dx=b[0]-a[0];dy=b[1]-a[1];norm2=dx*dx+dy*dy
    t=min(1,max(0,((q[0]-a[0])*dx+(q[1]-a[1])*dy)/norm2)) if norm2 else 0
    return math.dist(q,(a[0]+t*dx,a[1]+t*dy))

def lazy_geometry(box,q):
    x,y,X,Y=box;edges=[(x,y),(X,y),(X,Y),(x,Y)]
    lo=0 if x<=q[0]<=X and y<=q[1]<=Y else min(segment_distance(q,a,b) for a,b in zip(edges,edges[1:]+edges[:1]))
    return lo,max(math.dist(q,a) for a in edges)

def decide(mode,q,b,read,eps):
    if mode=="full":return label(math.dist(q,read()),eps),None
    if mode=="midpoint":return label(math.dist(q,[(b[0]+b[2])/2,(b[1]+b[3])/2]),eps),None
    low,high=(interval if mode=="certificate" else lazy_geometry)(b,q)
    if label(low,eps)==label(high,eps):return label(low,eps),[low,high]
    return label(math.dist(q,read()),eps),[low,high]

def public_index(prior):
    idx={}
    for name,records in group_names(prior).items():
        r,amb=representative(records)
        if r is None:idx[name]=None;continue
        p=prior["planes"][str(r["plane"])];x,y=r["xy"]
        cell=[math.floor(x/.5)*.5,math.floor(y/.5)*.5]
        idx[name]={"plane":r["plane"],"historical_ambiguous":amb,"old_center":p["table"][:3],"broad":p["box"],
                   "grid":[*cell,cell[0]+.5,cell[1]+.5]}
    return idx

def search(now,index,name,rank):
    order=sorted(now["planes"],key=lambda p:(math.dist(index["old_center"],now["planes"][p]["table"][:3]) if rank=="geometry" else 0,int(p)))
    acquired=[]
    for p in order:
        acquired.append(int(p))
        found,amb=representative([e for e in now["planes"][p]["receipts"] if e["name"]==name])
        if found is not None and not amb:return found,acquired
    return None,acquired

def patch_status(p):
    if p["state"]!="measured":return p["state"]
    flags=[sum(n>=2 for n in c)>=8 and c[4]>=2 for c in p["cell_counts"]]
    if all(flags):return "robust_positive"
    if flags[0]:return "nominal_positive"
    return "no_positive"

def compact(summary):
    if isinstance(summary,dict):return {k:compact(v) for k,v in sorted(summary.items(),key=lambda kv:str(kv[0]))}
    if isinstance(summary,set):return sorted(summary)
    return summary

def analyse(source):
    visits=source["visits"]; jobs=[]
    warm=defaultdict(set); size={}
    for v in visits.values():
        for p,s in v["planes"].items():size[(v["room"],v["visit"],int(p))]=s["bundle_bytes"]
    for room,group in itertools.groupby(sorted(visits.values(),key=lambda v:(v["room"],v["visit"])),key=lambda v:v["room"]):
        ordered=list(group)
        for old,now in zip(ordered,ordered[1:]):
            idx=public_index(old);old_names=group_names(old);now_names=group_names(now)
            key=f'{room}/{old["visit"]}/{now["visit"]}';pk=source["geometric_checks"][key]
            for name,meta in sorted(idx.items()):
                record={"room":room,"prior":old["visit"],"current":now["visit"],"name":name,"patch":patch_status(pk[name]),"runs":{}}
                jobs.append(record)
                if not meta:record["availability"]="weak_old";continue
                selected_old,amb=representative(old_names[name]);fine=selected_old["xy"]
                rq,ambnow=representative(now_names[name]);record["audit_current"]="ambiguous" if ambnow else "unwitnessed" if not rq else "unique"
                record["audit_old"]="ambiguous" if amb else "unique"
                record["ref"]={str(e):label(math.dist(fine,rq["xy"]),e) if rq and not amb and not ambnow else "unknown" for e in (0,.05,.10)}
                record["old_plane"]=meta["plane"];record["contains"]={}
                for idx_type in ("broad","grid"):
                    a,b,c,d=meta[idx_type];record["contains"][idx_type]=bool(a<=fine[0]<=c and b<=fine[1]<=d)
                record["availability"]="executable"
                for rank in ("geometry","plane_id"):
                    terminal,acqs=search(now,meta,name,rank)
                    target=record["runs"][rank]={"current_planes":acqs,"current_bundle_bytes":sum(size[(room,now["visit"],p)] for p in acqs),"now":bool(terminal),"shift":{}}
                    if rank=="geometry":
                        record["current_plane"]=terminal["plane"] if terminal else None
                    if terminal:
                        target["signed_current_center_agrees_with_room_association"]=bool(not ambnow and rq and math.dist(terminal["xy"],rq["xy"])<=.05)
                    for e in (0,.05,.10):
                        eps=str(e);target["shift"][eps]={}
                        for typ in ("broad","grid"):
                            slot=target["shift"][eps][typ]={}
                            for mode in ("certificate","lazy","midpoint","full","prefetch"):
                                reads=[]
                                def read():
                                    reads.append(meta["plane"]);return fine
                                if mode=="prefetch":read()
                                answer="unknown";bounds=None
                                if terminal and not meta["historical_ambiguous"]:
                                    if mode=="prefetch":answer=label(math.dist(terminal["xy"],fine),e)
                                    else:answer,bounds=decide(mode,terminal["xy"],meta[typ],read,e)
                                slot[mode]={"answer":answer,"read":bool(reads)}
                                if mode=="certificate" and bounds:slot[mode]["limits"]=bounds
                                if rank=="geometry" and e==.05:
                                    key2=(typ,mode)
                                    warm[key2].update((room,now["visit"],p) for p in acqs)
                                    if reads:warm[key2].add((room,old["visit"],meta["plane"]))
    stats={};room_counts={}
    for rank in ("geometry","plane_id"):
        panels={}
        for eps in ["0","0.05","0.1"]:
            for typ in ("broad","grid"):
                for mode in ("certificate","lazy","midpoint","full","prefetch"):
                    key=f"{typ}/{mode}/{eps}";c=Counter()
                    for j in jobs:
                        c["jobs"]+=1
                        if j["availability"]!="executable":c["weak_old"]+=1;continue
                        t=j["runs"][rank];r=t["shift"][eps][typ][mode];value=r["answer"]
                        if not j["contains"][typ]:c["invalid_envelope"]+=1
                        c["NOW_signed"]+=t["now"];c["current_probes"]+=len(t["current_planes"]);c["current_bytes"]+=t["current_bundle_bytes"]
                        c["current_first_probe_hit"]+=bool(t["now"] and len(t["current_planes"])==1)
                        c[f"SHIFT_{value}"]+=1;c[f"read_{value}"]+=r["read"];c["historical_reopens"]+=r["read"]
                        c["historical_bytes"]+=r["read"]*size[(j["room"],j["prior"],j["old_plane"])]
                        ref=j["ref"][eps];c[f"audit_{ref}"]+=1
                        if value!=ref:c[f"disagree_{value}_vs_{ref}"]+=1
                        if t["now"] and not t["signed_current_center_agrees_with_room_association"]:c["current_unverified_or_ambiguous"]+=1
                        if rank=="geometry" and eps=="0.05" and mode=="certificate":
                            rc=room_counts.setdefault(typ,{}).setdefault(j["room"],Counter());rc["jobs"]+=1;rc["NOW_signed"]+=t["now"]
                            rc["reopen"]+=r["read"];rc[value]+=1;rc["current_probes"]+=len(t["current_planes"])
                    panels[key]=dict(c)
        stats[rank]=panels
    patch={k:dict(Counter(j["patch"] for j in jobs if k=="all" or j["room"]==k)) for k in ["all",*sorted(set(j["room"] for j in jobs))]}
    ties=[]
    for j in jobs:
        if not j["runs"]:continue
        for rank,t in j["runs"].items():
            for eps,v in t["shift"].items():
                for typ,s in v.items():
                    if s["certificate"]["answer"]!=s["full"]["answer"] or s["certificate"]["answer"]!=s["lazy"]["answer"] or s["certificate"]["read"]!=s["lazy"]["read"]:ties.append([j["room"],j["prior"],j["name"],rank,eps,typ])
    out={"publisher_md5":source["md5"],"jobs":len(jobs),"visits":len(visits),"rooms":len(patch)-1,
         "finite_panels":stats,"per_room":room_counts,"patch":patch,"solver_disagreements":ties,
         "warm_combined":{"/".join(k):{"distinct_bundles":len(v),"bytes":sum(size[t] for t in v)} for k,v in warm.items()},
         "full_all_visits_bundles":{"count":len(size),"bytes":sum(size.values())},
         "historical_index_construction":{"count":sum(len(v["planes"]) for v in visits.values() if any(w["room"]==v["room"] and w["visit"]>v["visit"] for w in visits.values())),
                                          "compressed_bundle_bytes":sum(b for (room,n,_),b in size.items() if any(w["room"]==room and w["visit"]>n for w in visits.values()))}}
    return jobs,compact(out)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",type=Path,default=HERE/"observations.json");ap.add_argument("--out",type=Path,default=HERE);a=ap.parse_args()
    jobs,out=analyse(json.loads(a.source.read_bytes()));(a.out/"results.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    import gzip
    (a.out/"decisions.json.gz").write_bytes(gzip.compress(json.dumps(jobs,separators=(",",":"),allow_nan=False).encode(),mtime=0))
