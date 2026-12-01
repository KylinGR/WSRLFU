"""Summarize every error in the primary frozen 80%-target signature rule."""
from collections import Counter
from pathlib import Path
import argparse
from rank import load, save
from verification import Evaluator


def summarize(work):
    folds=load(work/"sealed_decisions/sha256_all.json")
    verifier=Evaluator(work/"evaluation",work/"candidates",folds.keys())
    swaps=Counter();unverified=Counter()
    for room in sorted(folds):
        for row in load(work/"sealed_decisions"/(room+".json"))["signed"]:
            idx=row["decisions"]["fused_0.8"]
            if idx is None:continue
            fields,matched,_=verifier.scene(room,row["now"])
            name=row["name"]
            if name in matched[idx]:continue
            if matched[idx]:swaps[(name,tuple(sorted(matched[idx])),name in fields)]+=1
            else:unverified[(name,name in fields)]+=1
    return dict(verified_as_another_name=[
        dict(requested=a,matched=list(b),current_target_witnessed=c,count=n) for (a,b,c),n in sorted(swaps.items())],
        unsupported=[dict(requested=a,current_target_witnessed=b,count=n) for (a,b),n in sorted(unverified.items())])

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("work",type=Path);ap.add_argument("output",type=Path)
    args=ap.parse_args();save(args.output,summarize(args.work))
