"""Frozen six-route policy evaluation, using one earlier trip for sensing and opportunity priors."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from replay import DEVELOPMENT, HERE, SIBLING, POLICIES, load_return, run


def read_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(task):
    raw, destination, route = task
    train = load_return(raw, DEVELOPMENT, [1, 3])
    test = load_return(raw, route["log"], route["parts"])
    result = run(test, train, False)
    (destination / (route["log"]+".json")).write_text(json.dumps(result, indent=2)+"\n")
    return result


def aggregate(routes):
    totals = {}
    for contract in ("status","raw"):
        totals[contract]={}
        for policy in POLICIES:
            rows=[r["summary"][contract][policy] for r in routes]
            totals[contract][policy]={k:sum(row[k] for row in rows)
                for k in ("jobs","reported","frames","packets","known_components")}
            totals[contract][policy]["disagree_with_dense"]=sum(len(row["disagree_with_dense"]) for row in rows)
    daily={}
    for r in routes:
        date=r["route"][:10]
        counts=daily.setdefault(date, {policy:0 for policy in POLICIES})
        for policy in POLICIES:
            counts[policy]+=r["summary"]["status"][policy]["reported"]
    primary=totals["status"]
    generic=min(("fields","any_new"),key=lambda p:(-primary[p]["reported"],primary[p]["frames"],p))
    target=primary["scope"]
    gate=all(target["reported"]>primary[p]["reported"] for p in ("fields","any_new","phase1"))
    gate=gate and target["frames"]<=primary[generic]["frames"]
    return dict(totals=totals, by_date_status_reports=daily, best_generic=generic,
                predeclared_gate=gate, oracle={c:sum(len(r["capacity_oracle"][c]) for r in routes) for c in totals},
                guards=sum(r["causal_replays_checked"] for r in routes),
                confirmed_receipts=sum(r["receipts_checked"] for r in routes))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    lock=json.loads((HERE/"freeze.json").read_text())
    for relative,digest in lock["code_sha256"].items():
        assert read_hash(HERE/relative)==digest, relative
    for row in json.loads((SIBLING/"sources.json").read_text()):
        assert read_hash(args.raw/row["file"])==row["sha256"], row["file"]
    routes=[r for r in json.loads((SIBLING/"registry.json").read_text()) if r["eligible"] and r["log"]!=DEVELOPMENT]
    assert [r["log"] for r in routes]==lock["policy_holdout_ids"] and len(routes)==6
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(worker,[(args.raw,args.out,r) for r in routes]))
    (args.out/"results.json").write_text(json.dumps(aggregate(results),indent=2)+"\n")


if __name__=="__main__":
    main()
