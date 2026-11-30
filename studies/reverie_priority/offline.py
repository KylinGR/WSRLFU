"""Offline scalar verification using only anonymous derived height bands, chair bits and path lengths."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

P=Path(__file__).resolve().parent
SPLITS=("train","val_unseen","test")
VARIANTS=("primary","narrow","wide")
CELLS=("up_lowest","up_highest","down_lowest","down_highest")


def possible_labels(bits,priority):
    # Construct the possible first positive by examining the ordered fields. An unknown
    # adds a candidate while leaving the search open; a definite mark ends the search.
    labels=set()
    for i in priority:
        if bits[i] in (1,-1):labels.add(i)
        if bits[i]==1:return labels
    labels.add(3)
    return labels


def check(a):
    report={}
    for split in SPLITS:
        report[split]={}
        for variant in VARIANTS:
            prefix=split+"_"+variant
            hcount=a[prefix+"_plateau_count"];all_jobs=a[prefix+"_rows"]
            buildings=np.unique(all_jobs[:,0]).astype(int)
            expected=json.loads((P/f"{split}_results.json").read_text())[variant]
            assert len(hcount)==expected["total_buildings"] and len(buildings)==expected["eligible_buildings"]
            assert np.count_nonzero(hcount<3)==expected["fewer_than_three_bands"]
            assert len(all_jobs)==expected["jobs"]
            group_summary={}
            rng=np.random.default_rng(12820001)
            sample=rng.integers(len(buildings),size=(20000,len(buildings))) if len(buildings) else []
            for cell in CELLS:
                upward=cell.startswith("up");low=cell.endswith("lowest")
                origin=0 if upward else 2
                priority=(0,1,2) if low else (2,1,0)
                returns=[];meters=[];outcomes=[0]*5
                for h in buildings:
                    rows=all_jobs[all_jobs[:,0]==h]
                    pieces=[]
                    for r in rows:
                        bits=list(r[6:9].astype(int))
                        partial=bits.copy();partial[origin]=-1
                        choices=possible_labels(partial,priority)
                        back=len(choices)>1
                        final=possible_labels(bits,priority) if back else choices
                        ans=next(iter(final)) if len(final)==1 else 4
                        outcomes[ans]+=1;pieces.append((back,2*r[2]*back))
                    returns.append(np.mean([v[0] for v in pieces]));meters.append(np.mean([v[1] for v in pieces]))
                wanted=expected["cells"][cell]
                assert np.isclose(np.mean(returns),wanted["read_fraction_if_issued"])
                assert np.isclose(np.mean(meters),wanted["mean_return_m_per_order"])
                estimate=.25*np.mean(meters)/(1-.25*np.mean(returns))
                assert np.isclose(estimate,wanted["threshold_lambda"])
                names=("low","middle","high","none","None")
                assert all(outcomes[j]==wanted["replies"].get(label,0) for j,label in enumerate(names))
                for price in (0.,.5,1.,2.,5.,10.,20.):
                    assert np.isclose(price*(1-.25*np.mean(returns))-.25*np.mean(meters),wanted["early_minus_defer_sensitivity"][str(price)])
                group_summary[cell]=np.array(meters)
            for direction,first,last in [("up","up_lowest","up_highest"),("down","down_highest","down_lowest")]:
                values=group_summary[first]-group_summary[last]
                ci=np.quantile(values[sample].mean(1),[.0125,.9875])
                assert np.allclose(ci,expected["directions"][direction]["simultaneous95"])
            report[split][variant]=dict(n_buildings=len(hcount),eligible=len(buildings),route_triples=len(all_jobs),
                paired_direction_priority_checks=4*len(all_jobs),all_registered_margins_and_reports_match=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=P/"offline_audit.json")
    a=p.parse_args()
    out=check(np.load(P/"anonymous_inputs.npz"))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
