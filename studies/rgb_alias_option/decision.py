"""Finite signed-report decisions on the same six motion branches for every policy."""
from itertools import product
from collections import defaultdict,Counter
import numpy as np

DIRECT=("pass","wait","descend")
SIDE=tuple("s_"+name for name in DIRECT)
SIGNS=(-1,0,1)
MODES=("direct","optional_sighted","optional_blind","optional_masked","forced_sighted","forced_blind","forced_masked")

def cost(r,a):
    if a==-1 or not r["ok"]:return 90
    return 0 if r["source"] and a==r["c"]==r["obs"] else 180

def classify(rows):
    counts=[sum(cost(r,k) for r in rows) for k in SIGNS]
    return SIGNS[np.argmin(counts)]

def rules(rows,mode):
    side_usable=not mode.endswith("masked")
    adaptable=mode.endswith("sighted")
    roots={};routes={};decl={};values={}
    for front in sorted({r["front"] for r in rows}):
        base=[r for r in rows if r["front"]==front]
        for r in base:
            s=r["side"] if r["path"] in SIDE and side_usable else -2
            key=f'{front}/{r["path"]}/{s}/{r["obs"]}'
            decl.setdefault(key,[]).append(r)
        for k in list(decl):
            if isinstance(decl[k],list):decl[k]=classify(decl[k])
        totals=defaultdict(list)
        for r in base:
            s=r["side"] if r["path"] in SIDE and side_usable else -2
            a=decl[f'{front}/{r["path"]}/{s}/{r["obs"]}']
            risk=r["time"]+cost(r,a)
            totals[r["path"],-3].append(risk)
            if r["path"] in SIDE:totals[r["path"],r["side"]].append(risk)
        direct_path=min(DIRECT,key=lambda p:np.mean(totals[p,-3]))
        constant=min(SIDE,key=lambda p:np.mean(totals[p,-3]))
        sides=sorted({r["side"] for r in base if r["path"] in SIDE})
        lateral=0.
        for s in sides:
            path=min(SIDE,key=lambda p:np.mean(totals[p,s])) if adaptable else constant
            routes[f"{front}/{s}"]=path
            lateral+=sum(totals[path,s])/len(totals[path,-3])
        direct_value=float(np.mean(totals[direct_path,-3]))
        root="side" if mode.startswith("forced") or (mode.startswith("optional") and lateral<direct_value) else direct_path
        roots[str(front)]=root;values[str(front)]={"direct":direct_value,"lateral":lateral,"extra_fee":direct_value-lateral}
    return dict(mode=mode,roots=roots,routes=routes,terminal=decl,fitted_prices=values)

def replay(policy,z):
    front=z["pass"]["front"];path=policy["roots"].get(str(front),"pass")
    if path=="side":path=policy["routes"].get(f'{front}/{z["s_pass"]["side"]}',"s_pass")
    row=z[path];visible=path in SIDE and not policy["mode"].endswith("masked")
    side=row["side"] if visible else -2
    answer=policy["terminal"].get(f'{front}/{path}/{side}/{row["obs"]}',-1)
    # If the front is new to calibration the default has no terminal entry and abstains.
    return row,answer,cost(row,answer)

def evaluate(rows,policies,n):
    worlds=defaultdict(dict)
    for r in rows:worlds[r["i"],r["g"],r["c"]][r["path"]]=r
    assert len(worlds)==4*n and all(len(z)==6 for z in worlds.values())
    values={k:np.zeros(n) for k in (*MODES,"oracle_blind_six")};times={k:0. for k in MODES};counts={k:Counter() for k in MODES}
    for (i,g,c),z in worlds.items():
        assert len({r["front"] for r in z.values()})==1
        assert len({z[p]["side"] for p in SIDE})==1
        for k,pol in policies.items():
            row,a,pen=replay(pol,z);val=row["time"]+pen
            values[k][i]+=val/4;times[k]+=row["time"]/(n*4)
            cnt=counts[k];cnt["assignments"]+=1;cnt[row["path"]]+=1
            status="failure" if not row["ok"] else "abstain" if a<0 else "supported" if not pen else "wrong" if a!=c else "correct_unsupported"
            cnt[status]+=1
    for i,c in product(range(n),(0,1)):
        bound={p:sum(worlds[i,g,c][p]["time"]+(0 if worlds[i,g,c][p]["ok"] and worlds[i,g,c][p]["source"] else 90) for g in (0,1))/2 for p in DIRECT+SIDE}
        values["oracle_blind_six"][i]+=min(bound.values())/2
    random=np.random.default_rng(1540500001)
    resample=np.concatenate([random.choice(np.arange(k,n,3),(20000,len(np.arange(k,n,3))),replace=True) for k in range(3)],axis=1)
    contrasts={}
    for left,right in (("direct","optional_sighted"),("optional_blind","optional_sighted"),("optional_masked","optional_sighted"),
                       ("direct","forced_sighted"),("direct","forced_masked"),("forced_masked","forced_sighted"),
                       ("oracle_blind_six","optional_sighted")):
        diff=values[left]-values[right];boot=diff[resample].mean(axis=1)
        contrasts[left+"__"+right]=dict(mean=float(diff.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),
            interval975=np.quantile(boot,[.0125,.9875]).tolist(),signed_layouts=[int((diff>1e-9).sum()),int((diff< -1e-9).sum()),int((abs(diff)<=1e-9).sum())])
    return dict(mean_priced={k:float(v.mean()) for k,v in values.items()},mean_seconds=times,counts={k:dict(v) for k,v in counts.items()},
                contrasts=contrasts,per_layout={k:v.tolist() for k,v in values.items()})
