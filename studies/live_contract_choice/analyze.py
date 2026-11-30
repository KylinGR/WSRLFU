from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,argparse,sys
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from planner import ALL,CONTRACTS,weight,penalty,play,train

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
N=36
def dump(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def sig(r):
    if not r or not r["turned"]:return -1
    _,_,n,w,b=r["f"];return int(b>=15 if n==1 else n>=2 and w>=7 and b>=max(7,.022*w**2))
def terminal(r):
    if not r or not r["turned"]:return -1
    o,g,n,w,b=r["f"]
    good=max(o,g)>=12 and abs(o-g)>=8 if n==1 else (n>=2 and w>=7 and max(o,g)>=max(12,.035*w*w) and abs(o-g)>=max(8,.025*w*w))
    return int(g>o) if good else -1
def pack(z):
    receipt={r["kind"]:r for r in z["receipts"]};first=receipt["initial"];end=receipt.get("cargo");c=z["config"]["cargo"]
    ok=bool(z["completed"] and z["core"]==0 and first["turned"] and first["source_pixels"][2]>=20 and abs(first["rail"]-1.68)<.1)
    source=bool(end and end["turned"] and end["source_pixels"][c]>=20 and abs(end["rail"])<.1)
    return dict(i=z["config"]["i"],g=z["config"]["shutter"],c=c,path=z["executor"],front=sig(receipt.get("front")),side=sig(receipt.get("side")),obs=terminal(end),ok=ok,source=source,time=z["time"]-z["decision"])
def outcome(r,y):
    if not r["ok"]:return "failed"
    if y<0:return "unknown"
    if y!=r["c"]:return "wrong"
    return "supported" if r["source"] and r["obs"]==y else "correct_unsupported"
def interval(values):
    v=np.asarray(values)
    rng=np.random.default_rng(164990001)
    ix=np.concatenate([rng.choice(np.arange(k,N,3),(20000,N//3),replace=True) for k in range(3)],axis=1)
    return dict(mean=float(v.mean()),interval95=np.quantile(v[ix].mean(axis=1),[.025,.975]).tolist(),
                positive_negative_tied=[int((v>1e-8).sum()),int((v< -1e-8).sum()),int((abs(v)<=1e-8).sum())])
def evaluate(rows,plans,online):
    worlds=defaultdict(dict)
    for r in rows:worlds[r["i"],r["g"],r["c"]][r["path"]]=r
    assert len(worlds)==4*N and all(set(z)==set(ALL) for z in worlds.values())
    result={};levels={}
    for ctr in CONTRACTS:
        result[ctr]={}
        for m,p in plans[ctr].items():
            raw=Counter();weighted=Counter();a1=Counter();route=Counter()
            loss=np.zeros(N);times=np.zeros(N)
            for (i,g,c),w in worlds.items():
                root,tag,r,y=play(w,p);label=outcome(r,y)
                if m=="free":
                    live=online[f"{i}/{g}/{c}/{ctr}"]
                    assert (root,tag,y,label)==(live["root"],live["path"],live["report"],live["status"])
                raw[label]+=1;wt=weight(r)/16;weighted[label]+=wt/N;a1[root]+=1;route[tag]+=1
                loss[i]+=wt*(r["time"]+penalty(r,y,ctr));times[i]+=wt*r["time"]
            result[ctr][m]=dict(unweighted=dict(raw),weighted=dict(weighted),root_actions=dict(a1),routes=dict(route),mean_priced=float(loss.mean()),mean_seconds=float(times.mean()))
            levels[ctr,m]=loss
    principal=(levels['forecast','common_first']-levels['forecast','free']+levels['signed','common_first']-levels['signed','free'])/2
    summary={"both_contracts":result,"primary_shared_minus_free":interval(principal),"primary_per_layout":principal.tolist()}
    for m in ("common_motor","always","never","no_omit","truth_fill"):
        d=sum(levels[ctr,m]-levels[ctr,'free'] for ctr in CONTRACTS)/2
        summary.setdefault("supplemental_minus_free",{})[m]=interval(d)
    sw=Counter();raw=Counter();weighted=Counter()
    for i,g,c in worlds:
        a=online[f"{i}/{g}/{c}/forecast"];b=online[f"{i}/{g}/{c}/signed"]
        sw["all_worlds"]+=1;pair=bool(a["acquired_front"] and b["acquired_front"])
        sw["has_both_root_images"]+=int(pair)
        sw["validated_switches"]+=int(pair and a["root"]!=b["root"])
        yy=a["status"];raw[yy]+=1;weighted[yy]+=weight({"c":c})/(16*N)
    summary.update(world_paired_switches=dict(sw),hypothetical_copy_of_forecast_without_new_source={"raw":dict(raw),"weighted":dict(weighted)})
    return summary
def harvest():
    assert (HERE/"collected.json").exists()
    output=[];live={};audit=Counter()
    for i,g,c in product(range(N),(0,1),(0,1)):
        cell=HERE/"raw"/f"{i:03}_{g}_{c}"
        z={p:read(cell/p/"episode.json") for p in (*ALL,*CONTRACTS)}
        for p in ALL:
            r=pack(z[p]);assert not z[p]["completed"] or r["obs"]==z[p]["declared"];output.append(r)
        for ctr in CONTRACTS:
            row=z[ctr];root=row["first"];path=("s_" if root=="side" else "")+row["continuation"];comparison=z[path]
            old={r["kind"]:r for r in comparison["receipts"]};new={r["kind"]:r for r in row["receipts"]}
            assert set(old)==set(new)
            for kind in old:
                assert (old[kind]["raw_sha"],old[kind]["time"],old[kind]["pose_sha"])==(new[kind]["raw_sha"],new[kind]["time"],new[kind]["pose_sha"])
            with np.load(cell/ctr/"motion.npz") as a,np.load(cell/path/"motion.npz") as b:
                assert all(np.array_equal(a[k],b[k]) for k in ("track","carriage"))
            cr=pack(row);ans=row["declared"];log=row["call_log"]
            live[f"{i}/{g}/{c}/{ctr}"]=dict(root=root,path=path,report=ans,status=outcome(cr,ans),acquired_front=bool(new.get("front",{}).get("turned")),call_count=len(log))
            audit["live_paths_matching_scripted"]+=1;audit["live_callback_calls"]+=len(log)
        for job in CONTRACTS:
            prefix=read(cell/job/"prefix.json")["checkpoints"].get("common_root")
            if job==CONTRACTS[0]:one=prefix
            else:audit["matched_motor_clock_across_contracts"]+=int(one==prefix and one is not None)
        for k in ("initial","front"):
            cams=[[r for r in z[ctr]["receipts"] if r["kind"]==k and r["turned"]] for ctr in CONTRACTS]
            audit["matched_"+k+"_across_contracts"]+=int(all(cams) and cams[0][0]["raw_sha"]==cams[1][0]["raw_sha"])
    return output,live,dict(audit)
def lock():
    assert not (HERE/"raw").exists() and not (HERE/"design_lock.json").exists()
    old=HERE.parent/"rgb_alias_option";r=read(old/"fit_records.json");plans=train(r)
    dump(HERE/"plans.json",plans)
    sources=[HERE/n for n in ("PROTOCOL.md","registry.json","analyze.py","planner.py","collect.py","plans.json")]
    sources+=[old/'fit_records.json',old/'assessment_lock.json',HERE.parent/'rgb_alias_patrol'/'native.py',HERE.parent/'rgb_alias_patrol'/'trace_test.py',HERE.parent/'rgb_alias_patrol'/'acquisition_lock.json']
    dump(HERE/"design_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),files={str(p.relative_to(ROOT)):sha(p) for p in sources}))
    print({ctr:{m:z["root"] for m,z in policies.items()} for ctr,policies in plans.items()},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("freeze","test"));a=p.parse_args()
    if a.cmd=="freeze":lock()
    else:
        rows,live,checks=harvest()
        dump(HERE/"test_records.json",rows);dump(HERE/"live_records.json",live);dump(HERE/"native_audit.json",checks);dump(HERE/"results.json",evaluate(rows,read(HERE/"plans.json"),live))
