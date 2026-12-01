"""Refit the timing cutoff at every tariff on six layouts, then score it on withheld layouts."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from records import Bank,bill,dump,load

HERE=Path(__file__).resolve().parent
PRICES=tuple(product((0,4,8,16,32),(0,45,90,180),(45,180,360)))


def free_costs(cost,selection):
    return np.where(selection,cost[...,0],cost[...,1])


def cutoff(cost,margins):
    unique=sorted(set(margins.ravel()))
    thresholds=[unique[0]-1]+[(a+b)/2 for a,b in zip(unique,unique[1:])]+[unique[-1]+1]
    return min(thresholds,key=lambda t:(round(float(free_costs(cost,margins<=t).mean()),10),t))


def fit(args):
    bank=Bank(args.native,"fit")
    stats=bank.averages()
    margins=np.subtract.outer(bank.leads,bank.lags)
    policies={}
    for prices in PRICES:
        cost=bill(stats,prices)
        gain=cost[...,1]-cost[...,0]
        policies["/".join(map(str,prices))]=dict(cut=float(cutoff(cost,margins)),lookup=(gain>1.e-9).tolist())
    dump(args.out,dict(metrics=stats.tolist(),leads=bank.leads,lags=bank.lags,
                       policies=policies,protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()))


def score(args):
    trained=load(args.frozen)
    out={}
    for split in ("test","offgrid"):
        b=Bank(args.native,split)
        stats=b.averages();margins=np.subtract.outer(b.leads,b.lags)
        d={}
        for prices in PRICES:
            key="/".join(map(str,prices));model=trained["policies"][key]
            cost=bill(stats,prices);gain=cost[...,1]-cost[...,0]
            best=gain>1e-9
            scalar=margins<=model["cut"];decisions={"cutoff":scalar}
            if split=="test":decisions["lookup"]=np.asarray(model["lookup"],dtype=bool)
            row=dict(cutoff=model["cut"],early_only_price=float(np.maximum(-gain,0).mean()),
                     late_only_price=float(np.maximum(gain,0).mean()),best_early=int(best.sum()),
                     ties=int((abs(gain)<1e-9).sum()),games=best.size)
            for k,v in decisions.items():
                diff=free_costs(cost,v)-cost.min(axis=2)
                row[k+"_optimal_or_tied"]=int((diff<=1e-7).sum())
                row[k+"_price"]=float(diff.mean())
                row[k+"_early"]=int(v.sum())
            d[key]=row
        out[split]=d
    dump(args.out,dict(frozen_sha256=sha256(args.frozen.read_bytes()).hexdigest(),prices=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["fit","test"])
    p.add_argument("native",type=Path);p.add_argument("out",type=Path);p.add_argument("--frozen",type=Path)
    a=p.parse_args();(fit if a.mode=="fit" else score)(a)
