"""Exhaustive open-loop and one-step contingent routing with terminal-action optimization."""
from itertools import product
from collections import defaultdict
from pathlib import Path
import json, gzip, argparse
import numpy as np
HERE=Path(__file__).resolve().parent
D=("pass","wait","descend");C=("forecast","signed")
def table(rows):
    bank=defaultdict(dict)
    for r in rows:bank[r["i"],r["g"],r["c"]][r["path"]]=r
    return bank
def add(r,y,ctr):
    if y==-1 or not r["ok"]:return 90
    if y!=r["c"]:return 180
    if ctr=="signed" and not (r["source"] and r["obs"]==y):return 180
    return 0
def routing_policies(sides):
    options=[(p,{}) for p in D]
    options.extend(("side",dict(zip(sides,moves))) for moves in product(D,repeat=len(sides)))
    return options
def score(bank,ctr,policy,fit=None,forced=False):
    root,side_paths=policy
    groups=defaultdict(list)
    for w in bank.values():
        s=w["s_pass"]["side"] if root=="side" else -2
        path="s_"+side_paths[s] if root=="side" else root
        r=w[path];groups[path,s].append(r)
    report={}
    for group,rr in groups.items():
        possible=tuple(product((0,1) if forced else (-1,0,1),repeat=3))
        choices=[sum((7 if r["c"] else 1)*add(r,p[r["obs"]+1],ctr) for r in rr) for p in possible]
        report[group]=possible[int(np.argmin(choices))] if fit is None else fit[group]
    losses=defaultdict(float)
    for group,rr in groups.items():
        for r in rr:
            y=report[group][r["obs"]+1]
            losses[r["i"]]+=(r["time"]+add(r,y,ctr))*(7 if r["c"] else 1)/16.
    return sum(losses.values())/len(losses),report,np.array([losses[i] for i in sorted(losses)])
def audit(training,testing,deployed):
    fit,ev=table(training),table(testing)
    assert {w["pass"]["front"] for w in fit.values()}=={0} and {w["pass"]["front"] for w in ev.values()}=={0}
    sides=sorted({w["s_pass"]["side"] for w in fit.values()})
    opts=routing_policies(sides);records={};values={}
    opt_by_first={}
    for ctr in C:
        records[ctr]=[score(fit,ctr,p)[:2] for p in opts]
        ordinary=min(range(len(opts)),key=lambda j:records[ctr][j][0])
        vals=score(ev,ctr,opts[ordinary],records[ctr][ordinary][1])[2]
        values[ctr,"free"]=vals
        opt_by_first[ctr]={r:min((j for j,p in enumerate(opts) if p[0]==r),key=lambda j:records[ctr][j][0]) for r in (*D,"side")}
    common=min((*D,"side"),key=lambda r:sum(records[ctr][opt_by_first[ctr][r]][0] for ctr in C))
    common_motor=min(range(len(opts)),key=lambda j:sum(records[ctr][j][0] for ctr in C))
    for ctr in C:
        j=opt_by_first[ctr][common]
        values[ctr,"common_first"]=score(ev,ctr,opts[j],records[ctr][j][1])[2]
        values[ctr,"common_motor"]=score(ev,ctr,opts[common_motor],records[ctr][common_motor][1])[2]
        for m in ("free","common_first","common_motor"):
            assert abs(float(values[ctr,m].mean())-deployed["both_contracts"][ctr][m]["mean_priced"])<1e-8
    v=sum(values[ctr,"common_first"]-values[ctr,"free"] for ctr in C)/2
    assert np.allclose(v,deployed["primary_per_layout"],atol=1e-8,rtol=0)
    rng=np.random.default_rng(164990001);b=np.zeros(20000)
    for j in range(3):
        a=v[j::3];ix=rng.integers(0,len(a),size=(20000,len(a)));b+=a[ix].sum(axis=1)/len(v)
    interval=np.quantile(b,[.025,.975])
    assert np.allclose(interval,deployed["primary_shared_minus_free"]["interval95"],rtol=0,atol=1e-8)
    return dict(exhaustive_routing_candidates_per_contract=len(opts),sides=sides,contracts=list(C),common_root=common,
                primary_mean=float(v.mean()),interval95=interval.tolist(),all_36_layout_differences_reproduced=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fit",type=Path);p.add_argument("--test",type=Path);a=p.parse_args()
    if a.fit and a.test:
        train=json.loads(a.fit.read_bytes());test=json.loads(a.test.read_bytes())
    else:
        with gzip.open(HERE/"public_inputs.json.gz","rt") as f:pack=json.load(f)
        train=pack["fit"];test=pack["test"]
    print(json.dumps(audit(train,test,json.loads((HERE/"results.json").read_bytes())),indent=2,sort_keys=True))
