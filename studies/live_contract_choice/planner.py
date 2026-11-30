"""Fit signed and predictive dispatch policies with optional/postponed conditioning on the operator."""
from collections import defaultdict
from itertools import product

DIRECT=("pass","wait","descend")
LATERAL=tuple("s_"+p for p in DIRECT)
ALL=DIRECT+LATERAL
CONTRACTS=("forecast","signed")
def weight(r):return (7 if r["c"] else 1)
def penalty(row,answer,contract):
    if not row["ok"] or answer<0:return 90.
    if answer!=row["c"]:return 180.
    if contract=="signed" and not(row["source"] and row["obs"]==answer):return 180.
    return 0.
def key(front,path,side,obs):return f"{front}/{path}/{side}/{obs}"
def terminal_fit(rows,contract,force):
    labels=(0,1) if force else (-1,0,1)
    buckets=defaultdict(list)
    for r in rows:
        s=r["side"] if r["path"] in LATERAL else -2
        buckets[key(r["front"],r["path"],s,r["obs"])].append(r)
    return {k:min(labels,key=lambda y:sum(weight(r)*penalty(r,y,contract) for r in rs)) for k,rs in buckets.items()}
def costs(rows,term,contract):
    out={}
    for path in ALL:
        subset=[r for r in rows if r["path"]==path]
        sides=sorted({r["side"] for r in subset}) if path in LATERAL else [-2]
        for s in sides:
            z=[r for r in subset if path in DIRECT or r["side"]==s]
            out[path,s]=sum(weight(r)*(r["time"]+penalty(r,term[key(r["front"],path,s,r["obs"])],contract)) for r in z)
    return out
def train(rows):
    plans={ctr:{} for ctr in CONTRACTS}
    for force in (False,True):
        modes=("no_omit",) if force else ("free","always","never","common_first","common_motor")
        terminal={ctr:terminal_fit(rows,ctr,force) for ctr in CONTRACTS}
        for ctr in CONTRACTS:
            for m in modes:plans[ctr][m]=dict(root={},next={},answer=terminal[ctr],force=force)
        for f in sorted({r["front"] for r in rows}):
            rs=[r for r in rows if r["front"]==f]
            sides=sorted({r["side"] for r in rs if r["path"] in LATERAL})
            q={ctr:costs(rs,terminal[ctr],ctr) for ctr in CONTRACTS}
            route={ctr:{s:min(LATERAL,key=lambda p:q[ctr][p,s]) for s in sides} for ctr in CONTRACTS}
            common_next={s:min(LATERAL,key=lambda p:sum(q[ctr][p,s] for ctr in CONTRACTS)) for s in sides}
            base={ctr:{p:q[ctr][p,-2] for p in DIRECT} for ctr in CONTRACTS}
            for ctr in CONTRACTS:base[ctr]["side"]=sum(q[ctr][route[ctr][s],s] for s in sides)
            common_root=min((*DIRECT,"side"),key=lambda p:sum(base[ctr][p] for ctr in CONTRACTS))
            shared_cost={p:sum(base[ctr][p] for ctr in CONTRACTS) for p in DIRECT}
            shared_cost["side"]=sum(q[ctr][common_next[s],s] for s in sides for ctr in CONTRACTS)
            common_motor_root=min((*DIRECT,"side"),key=shared_cost.get)
            for ctr in CONTRACTS:
                for m in modes:
                    p=plans[ctr][m]
                    chosen={"always":"side","never":min(DIRECT,key=base[ctr].get),"common_first":common_root,"common_motor":common_motor_root}.get(m,min((*DIRECT,"side"),key=base[ctr].get))
                    p["root"][str(f)]=chosen
                    moves=common_next if m=="common_motor" else route[ctr]
                    p["next"].update({f"{f}/{s}":path for s,path in moves.items()})
    for ctr in CONTRACTS:plans[ctr]["truth_fill"]=plans["forecast"]["no_omit"]
    return plans
def play(w,plan):
    f=w["pass"]["front"];a=plan["root"].get(str(f),"pass")
    s=-2
    if a=="side":
        s=w["s_pass"]["side"];p=plan["next"].get(f"{f}/{s}","s_pass")
    else:p=a
    r=w[p]
    y=plan["answer"].get(key(f,p,s,r["obs"]),1 if plan["force"] else -1) if r["ok"] else -1
    return a,p,r,y
