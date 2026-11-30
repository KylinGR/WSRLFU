"""Derive all statements, citations, pose labels and authorization tables independently."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from audit_bound import interval,small

HERE=Path(__file__).resolve().parent
CLASSES=("chair","sofa","toilet")
POSES=("nominal","left05","right05","rotate_minus2","rotate_plus2")
QUERIES=("exists","first")
GROUPS=tuple(f"{c}/{q}{suffix}" for c in CLASSES for q in QUERIES
             for suffix in ("","/yes_or_named","/complete_negative"))


@lru_cache(None)
def possible(v,q):
    outcomes=set()
    for w in product(*[(0,1) if a<0 else (a,) for a in v]):
        outcomes.add(int(any(w)) if q=="exists" else next((i for i,b in enumerate(w) if b),3))
    return outcomes


def choose(v,grades,q):
    values=possible(tuple(v),q)
    if len(values)>1:return None,()
    answer=next(iter(values))
    if q=="exists" and answer:
        pos=max((i for i,b in enumerate(v) if b==1),key=lambda i:(grades[i],-i))
        return answer,(pos,)
    return answer,tuple(range(answer+1)) if q=="first" and answer!=3 else (0,1,2)


def route(sign,grades,q):
    v=[s if g>=950 else -1 for s,g in zip(sign,grades)]
    initial=v[:2]+[-1]
    a,w=choose(initial,grades,q)
    if a is not None or all(choose(initial[:2]+[v3],grades,q)[0] is None for v3 in (0,1)):
        return 2,a,w
    a,w=choose(v,grades,q)
    return 3,a,w


def verdict(q,a,w,sign,reference,overlap):
    can=possible(tuple(reference),q)
    if a not in can:return "wrong"
    if len(can)!=1:return "indeterminate"
    licensed=all(reference[t]==sign[t] and (sign[t]==0 or overlap[t]) for t in w)
    return "supported" if licensed else "true_unsupported"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_part(rows,poses,allowed):
    counts={k:Counter() for k in GROUPS}
    policies=defaultdict(Counter)
    nreads=0; missing=0; changed=set(); both=Counter()
    for i,(r,refs) in enumerate(zip(rows,poses,strict=True)):
        assert set(refs)==set(POSES)
        assert r["gold"]==refs["nominal"]["gold"]
        assert [[int(x>=.5) for x in f] for f in r["iou"]]==refs["nominal"]["overlap"]
        missing+=int(any(r["missing"]))
        failed=set()
        for c,label in enumerate(CLASSES):
            signs=tuple(v[c] for v in r["channels"]["context"]["sign"])
            grades=tuple(v[c] for v in r["channels"]["context"]["grade"])
            for q in QUERIES:
                base=f"{label}/{q}"
                reads,a,w=route(signs,grades,q);nreads+=reads
                if a is None:
                    for name in ("all_admissible","pooled","directional"):policies[name]["withheld"]+=1
                    continue
                positive=a==1 if q=="exists" else a!=3
                group=f"{base}/"+("yes_or_named" if positive else "complete_negative")
                status={p:verdict(q,a,w,signs,[v[c] for v in ref["gold"]],[v[c] for v in ref["overlap"]])
                        for p,ref in refs.items()}
                nominal=status["nominal"]=="supported";good=all(v=="supported" for v in status.values())
                if good!=nominal:changed.add(i)
                both[str((nominal,good))]+=1
                for k in (base,group):
                    ct=counts[k]
                    ct["issued"]+=1
                    ct["unsupported"]+=int(not good)
                    ct["nominal_unsupported"]+=int(not nominal)
                    for p,v in status.items():ct["unsupported_"+p]+=int(v!="supported")
                for name,permitted in (("all_admissible",True),("pooled",allowed.get(base,False)),
                                       ("directional",allowed.get(group,False))):
                    ct=policies[name]
                    if not permitted:ct["withheld"]+=1;continue
                    ct["issued"]+=1;ct["nominal_supported"]+=int(nominal);ct["robust_supported"]+=int(good)
                    if positive:ct["affirmative_or_named"]+=1
                    if not good:failed.add(name)
        for name in ("all_admissible","pooled","directional"):
            policies[name]["visits_with_unsupported"]+=int(name in failed)
    for v in counts.values():
        v["issued"]+=0;v["unsupported"]+=0
    return counts,policies,dict(reads=nreads,missing_visits=missing),dict(nominal_vs_joint=dict(both),visits_with_changed_issued_support=len(changed))


def old_policy(folder):
    ref=json.loads((folder/"results.json").read_bytes())["controller"]["batch/context/reachable"]
    tally=Counter()
    for r in read(folder/"test_values.jsonl"):
        for c in range(3):
            sign=[v[c] for v in r["channels"]["context"]["sign"]]
            grades=[v[c] for v in r["channels"]["context"]["grade"]]
            for q in QUERIES:
                n,a,w=route(sign,grades,q)
                outcome="abstain" if a is None else verdict(q,a,w,sign,[v[c] for v in r["gold"]],[v[c]>=.5 for v in r["iou"]])
                tally[outcome]+=1;tally["jobs"]+=1;tally["reads"]+=n
                tally["early_supported"]+=int(outcome=="supported" and n==2)
                tally["supported_positive"]+=int(outcome=="supported" and (a==1 if q=="exists" else a!=3))
    assert dict(tally)==ref["adaptive"]["total"]
    return dict(tally)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?",default=HERE)
    parser.add_argument("--v3",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args();p=a.folder
    auth=json.loads((p/"authorization.json").read_text());res=json.loads((p/"results.json").read_text())
    assert digest(p/"authorization.json")==(p/"authorization.sha256").read_text().strip()
    data={}
    for split,n in (("calibration",483),("test",242)):
        rows=read(p/f"{split}_values.jsonl");poses=read(p/f"{split}_poses.jsonl")
        assert len(rows)==len(poses)==n
        counts,policies,audit,stress=check_part(rows,poses,auth["authorize"])
        target=auth["source_statistics"] if split=="calibration" else res["groups"]
        for group,ct in counts.items():
            for k,v in ct.items():assert target[group][k]==v
        assert audit==(auth["audit"] if split=="calibration" else res["test_audit"])
        if split=="test":
            for policy,ct in policies.items():assert dict(ct)==res["policies"][policy]
        data[split]=dict(audit=audit,pose_stress=stress,groups=counts,policies=policies)
    bounds={};joint_within=0
    for k in GROUPS:
        v=data["calibration"]["groups"][k];w=data["test"]["groups"][k]
        lo,frac,t,u=interval(v["issued"],v["unsupported"],483,242)
        bounds[k]=dict(min_issued=lo,max_error_fraction=float(frac),worst_t=t,worst_u=u)
        assert bounds[k]==auth["bounds"][k]
        assert auth["authorize"][k]==(lo>0 and frac<=Fraction(1,10))
        joint_within+=int(w["issued"]>=lo and (w["issued"]==0 or Fraction(w["unsupported"],w["issued"])<=frac))
    out={"group_bounds":bounds,"groups_jointly_enclosed_in_realized_catalog":joint_within,
         "groups_authorized":sum(auth["authorize"].values()),"partitions":data,
         "exhaustive_three_class_coverage":small()}
    if a.v3:out["v3_policy"]=old_policy(a.v3)
    with a.output.open("x") as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")


if __name__=="__main__":main()
