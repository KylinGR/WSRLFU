"""Independent enumeration of candidate support reads, interval witnesses and caching."""
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def classify(d):
    if d>=.30:return "large"
    if d<.20:return "small"
    return "borderline"

def observations(planes,name):
    valid=[(r["xy"],r["n"],int(p)) for p,v in planes.items() for r in v["receipts"] if r["name"]==name and r["xy"] is not None]
    valid.sort(key=lambda t:(-t[1],t[2]))
    amb=any(math.dist(a[0],b[0])>.05 for i,a in enumerate(valid) for b in valid[i+1:])
    return valid,amb
def run():
    seen=json.loads((ROOT/"observations.json").read_text());products=json.loads(gzip.decompress((ROOT/"decisions.json.gz").read_bytes()));summary=json.loads((ROOT/"results.json").read_text())
    n=0;extrema=0;changes=collections.Counter();witnesses={};registered_names=set()
    for roomvisit,old in seen["visits"].items():
        if any(v["room"]==old["room"] and v["visit"]>old["visit"] for v in seen["visits"].values()):
            names={r["name"] for p in old["planes"].values() for r in p["receipts"]}
            registered_names.update((old["room"],old["visit"],s) for s in names)
    assert registered_names=={(j["room"],j["prior"],j["name"]) for j in products};assert len(registered_names)==len(products)
    for j in products:
        a=seen["visits"][f'{j["room"]}/{j["prior"]}']["planes"];b=seen["visits"][f'{j["room"]}/{j["current"]}']["planes"]
        hist,amb=observations(a,j["name"]);obs,ambnow=observations(b,j["name"])
        if not hist:assert not j["runs"];continue
        full=hist[0][0];s=a[str(hist[0][2])];x,y=full
        for rank,v in j["runs"].items():
            order=sorted(b,key=lambda i:(sum((aa-bb)**2 for aa,bb in zip(s["table"][:3],b[i]["table"][:3])) if rank=="geometry" else 0,int(i)))
            prefix=[];found=None
            for i in order:
                prefix.append(int(i));group,problem=observations({i:b[i]},j["name"])
                if group and not problem:found=group[0][0];break
            assert prefix==v["current_planes"] and bool(found)==v["now"]
            for typ in ("broad","grid"):
                origin=s["box"] if typ=="broad" else [math.floor(i*2)/2 for i in full]+[math.floor(i*2)/2+.5 for i in full]
                L,B,R,T=origin
                assert L<=x<=R and B<=y<=T
                values=v["shift"]["0.05"][typ]
                if not found or amb:
                    assert values["certificate"]["answer"]=="unknown" and not values["certificate"]["read"];continue
                q,r=found
                closest=(min(max(q,L),R),min(max(r,B),T))
                candidates=[closest,(L,B),(L,T),(R,B),(R,T)]
                closest=max(0,math.dist(found,closest));farthest=max(math.dist(found,t) for t in candidates)
                got=values["certificate"];assert len(got["limits"])==2 and all(abs(u-v)<1e-10 for u,v in zip((closest,farthest),got["limits"]))
                ref=classify(math.dist(full,found));need=classify(closest)!=classify(farthest)
                assert got["read"]==need and got["answer"]==ref
                assert values["full"]["answer"]==ref and values["lazy"]["answer"]==ref and values["lazy"]["read"]==need
                n+=1;extrema+=int(need)
                if rank=="geometry":
                    changes[(typ,ref,need)]+=1
                    k=typ+"/"+("reopened" if need else "sealed")+"/"+ref
                    if k not in witnesses:
                        witnesses[k]={"room":j["room"],"older_visit":j["prior"],"current_visit":j["current"],"name":j["name"],"first_plane":v["current_planes"][0],"found_plane":prefix[-1],
                                      "old_box":origin,"current_xy":found,"compatible_extrema_m":[closest,farthest],"old_xy":full,"measured_shift_m":math.dist(full,found),"decision":ref,"old_reopened":need}
    assert not summary["solver_disagreements"]
    return {"status":"passed","jobs":len(registered_names),"valid_rank_and_index_checks_at_e05":n,"strictly_needed_reads_in_checks":extrema,
            "room_first_witnesses_deterministic":witnesses,"panels_checked":2*2,"original_data_md5":seen["md5"],
            "hashes":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ["PROTOCOL.md","observations.json","decisions.json.gz","results.json"]}}
if __name__=="__main__":(ROOT/"audit.json").write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
