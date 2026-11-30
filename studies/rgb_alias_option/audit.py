"""Independent physical joins and direct normal-form optimum of the calibrated policies."""
from pathlib import Path
import argparse,hashlib,json
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"rgb_alias_patrol"
D=("pass","wait","descend");S=tuple("s_"+p for p in D);LABELS=(-1,0,1)
def physical(split,n,direct,side):
    total=Counter()
    for i,g,c in product(range(n),(0,1),(0,1)):
        cell=f"{i:03}_{g}_{c}"
        baseline=side/cell/"s_pass"
        ref=json.loads((baseline/"episode.json").read_bytes());rr={r["kind"]:r for r in ref["receipts"]}
        with np.load(baseline/"motion.npz") as f:
            v=f["track"];expected=v[v[:,0]<ref["decision"]-1e-8]
        if split=="test":
            ref_motor=json.loads((baseline/"prefix.json").read_bytes())["checkpoints"]["before_side_motion"]
        for path in D:
            loc=direct/cell/path
            row=json.loads((loc/"episode.json").read_bytes());rec={r["kind"]:r for r in row["receipts"]}
            assert row["config"]==ref["config"] and row["first"]==row["continuation"]==path
            assert "side" not in rec
            total["new_direct_branches"]+=1;total["completed"]+=int(row["completed"])
            total["same_front_decision_time"]+=int(row["decision"]==ref["decision"])
            for k,r in rec.items():
                if r["turned"]:
                    a=np.asarray(Image.open(loc/(k+".png")).convert("RGB"));assert hashlib.sha256(a.tobytes()).hexdigest()==r["raw_sha"]
                    total["png_checked"]+=1
                if k in ("initial","front"):
                    same=r["raw_sha"]==rr[k]["raw_sha"] and (r["pose_sha"],r["time"])==(rr[k]["pose_sha"],rr[k]["time"])
                    total[k+"_hash_pose_time_equal"]+=int(same)
            with np.load(loc/"motion.npz") as f:
                v=f["track"];this=v[v[:,0]<row["decision"]-1e-8]
                total["common_sampled_trace"]+=int(np.array_equal(expected,this))
            if split=="test":
                log=json.loads((loc/"prefix.json").read_bytes())["checkpoints"]["before_direct_motion"]
                total["common_20ms_hash_to_front_action"]+=int(log==ref_motor)
    return dict(total)

def risk(r,y):
    if y==-1 or not r["ok"]:return 90.
    if r["source"] and y==r["obs"]==r["c"]:return 0.
    return 180.

def choose_terminal(z,path,allow_symbol):
    pairs=defaultdict(list)
    for r in z:
        if r["path"]==path:pairs[(r["side"] if allow_symbol else -2,r["obs"])].append(r)
    # Exhaustive normal form for the terminal mapping (3^3 per symbol).
    by_side=sorted({s for s,v in pairs})
    maps={};value=0.
    for side in by_side:
        losses=[]
        for labels in product(LABELS,repeat=3):
            losses.append(sum(r["time"]+risk(r,labels[obs+1]) for obs in LABELS for r in pairs.get((side,obs),[])))
        j=int(np.argmin(losses));value+=losses[j];maps[side]=list(product(LABELS,repeat=3))[j]
    return value,maps

def oracle_check(rows,pol,n):
    by=defaultdict(list)
    for r in rows:by[r["front"]].append(r)
    errors=0
    for front,all_rows in by.items():
        prices_d=[choose_terminal(all_rows,p,False)[0] for p in D]
        for mode,obj in pol.items():
            by_side={s:[r for r in all_rows if r["side"]==s] for s in (-1,0,1) if any(r["side"]==s and r["path"] in S for r in all_rows)}
            if mode.endswith("sighted"):
                price=sum(min(choose_terminal(data,p,True)[0] for p in S) for data in by_side.values())
            else:
                price=min(choose_terminal(all_rows,p,not mode.endswith("masked"))[0] for p in S)
            expected=D[int(np.argmin(prices_d))]
            if mode.startswith("forced") or (mode.startswith("optional") and price<min(prices_d)):expected="side"
            errors+=int(expected!=obj["roots"][str(front)])
    assert not errors
    return dict(registered_modes=len(pol),front_bins=len(by),calibration_root_disagreements=errors)

def main():
    p=argparse.ArgumentParser();p.add_argument("--direct-root",type=Path,default=HERE);p.add_argument("--side-root",type=Path,default=OLD);a=p.parse_args()
    report={}
    for split,n in (("fit",18),("test",60)):
        report[split]=physical(split,n,a.direct_root/(split+"_direct"),a.side_root/(split+"_fixed_optics"))
    pol=json.loads((HERE/"plans.json").read_bytes())
    report["independent"]=oracle_check(json.loads((HERE/"fit_records.json").read_bytes()),pol,18)
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=="__main__":main()
