"""Solve the fixed finite decision tree and compare two policies on paired motor outcomes."""
from pathlib import Path
from itertools import product
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import numpy as np
from optical import side_visibility, audit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARENT=HERE.parent/"window_belief_search"
ROUTES=("s_pass","s_wait","s_descend")
REPORTS=(-1,0,1)
SEED=1540400001


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    p.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")


def check(p):
    for file,v in json.loads(p.read_bytes())["files"].items():
        assert digest(ROOT/file)==v,file


def lock(names,filename,**kw):
    from datetime import datetime, timezone
    p=HERE/filename
    assert not p.exists()
    paths={str(s.relative_to(ROOT)):digest(s) for s in names}
    if filename=="acquisition_lock.json":
        previous=json.loads((PARENT/"acquisition_lock.json").read_bytes())["files"]
        paths.update(previous)
    save(p,dict(files=paths,utc=datetime.now(timezone.utc).isoformat(),**kw))


def read(split,n,design):
    rows=[]
    for i,g,c in product(range(n),(0,1),(0,1)):
        for path in ROUTES:
            z=json.loads((HERE/(split+"_"+design)/f"{i:03}_{g}_{c}"/path/"episode.json").read_bytes())
            rec={r["kind"]:r for r in z["receipts"]}
            side=side_visibility(rec.get("side"))
            initial=rec["initial"]
            ok=bool(z["completed"] and z["core"]==0 and initial["turned"] and initial["source_pixels"][2]>=20 and abs(initial["rail"]-1.68)<.1)
            t=rec.get("cargo")
            obs=z["declared"] if t is not None else -1
            source=bool(t and t["turned"] and abs(t["rail"])<.10 and t["source_pixels"][c]>=20)
            rows.append(dict(i=i,g=g,c=c,path=path,side=int(side),obs=int(obs),source=source,ok=ok,
                             elapsed=z["time"]-z["decision"]))
    return rows


def loss(row,report):
    if not row["ok"] or report==-1:
        return 90.
    return 0. if row["source"] and report==row["obs"]==row["c"] else 180.


def policy(rows,sighted):
    ans={}; paths={}
    for side in (-1,0,1) if sighted else (0,):
        group=[r for r in rows if not sighted or r["side"]==side]
        if not group:
            paths[str(side)]="s_pass"
            continue
        costs={}
        for path in ROUTES:
            z=[r for r in group if r["path"]==path]
            total=sum(r["elapsed"] for r in z)
            for obs in (-1,0,1):
                cell=[r for r in z if r["obs"]==obs]
                values=[sum(loss(r,y) for r in cell) for y in REPORTS]
                y=REPORTS[min(range(len(REPORTS)),key=values.__getitem__)]
                ans[f"{side}/{path}/{obs}"]=y
                total+=min(values)
            costs[path]=total/len(z)
        paths[str(side)]=min(ROUTES,key=costs.__getitem__)
    return dict(sighted=sighted,paths=paths,answers=ans)


def apply(z,policy):
    side=z[0]["side"] if policy["sighted"] else 0
    assert len(set(r["side"] for r in z))==1
    tag=policy["paths"].get(str(side),"s_pass")
    row=next(r for r in z if r["path"]==tag)
    answer=policy["answers"].get(f'{side}/{tag}/{row["obs"]}',-1)
    receipt=loss(row,answer)
    return row["elapsed"]+receipt,row,answer,receipt


def summary(rows,pol,n):
    by=defaultdict(list)
    for r in rows: by[r["i"],r["g"],r["c"]].append(r)
    levels={method:np.zeros(n) for method in ("sighted","blind","optimal_blind_oracle")}
    counts={key:Counter() for key in pol}
    for (i,g,c),z in by.items():
        for k,p in pol.items():
            total,row,a,penalty=apply(z,p)
            levels[k][i]+=total/4
            cnt=counts[k];cnt["assignments"]+=1;cnt[row["path"]]+=1
            status="failure" if not row["ok"] else "abstain" if a==-1 else "supported" if penalty==0. else "wrong_or_unsupported"
            cnt[status]+=1
    # Give a masked policy the realized nuisance, cargo, all three cost laws and a perfect terminal
    # reader. It chooses a shared continuation across shutters for this pair. This can favor blindness.
    for i,c in product(range(n),(0,1)):
        values=[]
        for path in ROUTES:
            same=[r for g in (0,1) for r in by[i,g,c] if r["path"]==path]
            values.append(np.mean([r["elapsed"]+(0. if r["ok"] and r["source"] else 90.) for r in same]))
        levels["optimal_blind_oracle"][i]+=min(values)/2
    random=np.random.default_rng(SEED)
    resamples=np.concatenate([random.choice(np.arange(k,n,3),(20000,len(np.arange(k,n,3))),replace=True) for k in range(3)],axis=1)
    differences={}
    for k in ("blind","optimal_blind_oracle"):
        v=levels[k]-levels["sighted"]
        lower,upper=np.quantile(v[resamples].mean(axis=1),[.025,.975])
        differences[k+"_minus_sighted"]=dict(mean=float(v.mean()),interval95=[float(lower),float(upper)],signed_layouts=[int((v>1e-9).sum()),int((v< -1e-9).sum()),int((abs(v)<=1e-9).sum())])
    return dict(means={k:float(v.mean()) for k,v in levels.items()},counts={k:dict(v) for k,v in counts.items()},
                per_layout={k:v.tolist() for k,v in levels.items()},contrasts=differences)


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("freeze","fit","test"));p.add_argument("--design",default="fixed_optics");a=p.parse_args()
    if a.stage=="freeze":
        assert not list(HERE.glob("fit_*")) and not list(HERE.glob("test_*"))
        files=[HERE/n for n in ("PROTOCOL.md","native.py","score.py","optical.py")]
        lock([*files,PARENT/"acquisition_lock.json"],"acquisition_lock.json",design=a.design)
        return
    al=HERE/"acquisition_lock.json";check(al);design=json.loads(al.read_bytes())["design"]
    if a.stage=="fit":
        assert not list(HERE.glob("test_*"))
        rows=read("fit",18,design)
        policies={k:policy(rows,k=="sighted") for k in ("blind","sighted")}
        save(HERE/"fit.json",dict(policies=policies,summary=summary(rows,policies,18),optics=audit(HERE/("fit_"+design),18)))
        lock([al,HERE/"fit.json"],"test_lock.json")
        return
    check(HERE/"test_lock.json")
    pol=json.loads((HERE/"fit.json").read_bytes())["policies"]
    rows=read("test",60,design)
    save(HERE/"records.json",rows)
    save(HERE/"results.json",dict(optics=audit(HERE/("test_"+design),60),evaluation=summary(rows,pol,60)))


if __name__=="__main__":
    main()
