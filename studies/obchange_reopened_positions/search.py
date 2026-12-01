"""Can patrol continue a recorded surface inspection before deciding that its target disappeared?"""
from collections import Counter,defaultdict
import json
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from extract import HERE,group_names,representative
from replay import public_index
def tickets(source):
    out=[]
    for old in source["visits"].values():
        nextv=sorted((v for v in source["visits"].values() if v["room"]==old["room"] and v["visit"]>old["visit"]),key=lambda v:v["visit"])
        if not nextv:continue
        now=nextv[0];idx=public_index(old)
        for name,meta in idx.items():
            item={"room":old["room"],"prior":old["visit"],"name":name,"candidates":[]};out.append(item)
            if meta is None:continue
            oldt=old["planes"][str(meta["plane"])]["table"]
            nearest=sorted(now["planes"],key=lambda p:(math.dist(oldt[:3],now["planes"][p]["table"][:3]),int(p)))
            for rank,p in enumerate(nearest):
                current=now["planes"][p];t=current["table"];r,amb=representative([e for e in current["receipts"] if e["name"]==name])
                features=[math.log1p(math.dist(oldt[:3],t[:3])),math.log1p(abs(oldt[3]-t[3])),math.log1p(rank),int(p)==meta["plane"]]
                item["candidates"].append({"surface":int(p),"features":features,"real":int(r is not None and not amb),"bytes":current["bundle_bytes"]})
    return out
def fit(train):
    X=np.asarray([v["features"] for v in train],float);Y=np.asarray([v["real"] for v in train])
    mu=X.mean(0);sd=X.std(0);mu[-1]=0;sd[-1]=1;sd[sd==0]=1
    A=np.c_[np.ones(len(X)),(X-mu)/sd]
    def f(w):
        z=A@w
        return np.logaddexp(0,z).sum()-Y@z+.5*w[1:]@w[1:],A.T@(expit(z)-Y)+np.r_[0,w[1:]]
    o=minimize(f,np.zeros(A.shape[1]),jac=True,method="BFGS",options={"gtol":1e-6})
    if not o.success and np.max(np.abs(o.jac))>1e-4:raise RuntimeError(o.message)
    return mu,sd,o.x
def run(jobs):
    rooms=sorted(set(j["room"] for j in jobs));out={};examples={}
    for rm in rooms:
        train=[p for j in jobs if j["room"]!=rm for p in j["candidates"]];mu,sd,w=fit(train);out[rm]={"fit":{"train_rooms":[r for r in rooms if r!=rm],"train_rows":len(train),"mean":mu.tolist(),"std":sd.tolist(),"coef":w.tolist()}}
        for mode in ("nearest","plane_id","trained"):
            r=out[rm][mode]={};traces=[]
            for j in sorted((x for x in jobs if x["room"]==rm),key=lambda x:(x["prior"],x["name"])):
                cs=j["candidates"]
                def prob(v):return float(w[0]+((v["features"]-mu)/sd)@w[1:])
                order=sorted(cs,key=lambda v:(-prob(v) if mode=="trained" else v["features"][2] if mode=="nearest" else 0,v["surface"]))
                traces.append(order)
                if order and not order[0]["real"] and any(x["real"] for x in order[1:]) and (rm,mode) not in examples:
                    pos=next(i for i,x in enumerate(order) if x["real"]);examples[(rm,mode)]={"name":j["name"],"old_visit":j["prior"],"missed_surface":order[0]["surface"],"encountered_surface":order[pos]["surface"],"paid_calls_to_encounter":pos+1}
            for budget in (1,2,4,9999):
                c=Counter()
                for tr in traces:
                    c["jobs"]+=1
                    if not tr:c["unexecutable"]+=1;continue
                    found=False
                    for x in tr[:budget]:
                        c["whole_bundles"]+=1;c["bytes"]+=x["bytes"]
                        if x["real"]:found=True;break
                    c["positive"]+=found;c["undetermined"]+=not found
                    if not tr[0]["real"]:
                        c["first_miss"]+=1;c["refuted_first_miss_disappearance"]+=any(x["real"] for x in tr[1:]);c["unverified_first_miss_disappearance"]+=not any(x["real"] for x in tr[1:])
                r["all" if budget==9999 else str(budget)]=dict(c)
    summary={}
    for m in ("nearest","plane_id","trained"):
        summary[m]={k:dict(sum((Counter(out[rm][m][k]) for rm in rooms),Counter())) for k in ["1","2","4","all"]}
    return {"by_room":out,"pooled":summary,"first_recovery_examples":{"/".join(k):v for k,v in examples.items()}}
if __name__=="__main__":
    source=json.loads((HERE/"observations.json").read_bytes());result=run(tickets(source));(HERE/"search_results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
