"""Score matched physical exposures; freeze calibration decisions before opening test trajectories."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

LEADS = (24,31,38,45)
LAGS = (4,8,12)
DIMS = ("loss","elapsed","reads","correct","unsupported","open","active","complete")


def stats(row):
    active = int(row["side"] == 1)
    reads = sum(e["a"].startswith("read") for e in row["events"])
    assert reads == (1 if row["lag"] == 0 else active)
    assert row["route"] == ("descend" if active else "pass")
    correct = wrong = 0.
    if active and row["receipt"]:
        frames = [r for r in row["receipt"] if r["open"] == 1]
        assert len(frames) == 2 and {r["cargo"] for r in frames} == {0,1}
        for f in frames:
            if f["y"] < 0:
                continue
            if f["eligible"] and f["cargo"] == f["y"] and row["served"]:
                correct += .5
            else:
                wrong += .5
    missing = active - correct - wrong
    loss = row["elapsed"] + 8*reads + 90*missing + 180*wrong
    return dict(zip(DIMS, (loss,row["elapsed"],reads,correct,wrong,missing,active,int(row["served"]))))


def scenarios(path, split):
    n = 6 if split == "fit" else 12
    assert len(list((path/split).glob("*/*.json"))) == n*2*4*4
    pairs = defaultdict(list)
    for i,w,l in itertools.product(range(n), (0,1), LEADS):
        src = path/split/f"{i:02d}_{w}"
        baseline = json.loads((src/f"lead{l}_lag0.json").read_bytes())
        before = stats(baseline)
        for d in LAGS:
            late = json.loads((src/f"lead{l}_lag{d}.json").read_bytes())
            assert baseline["nav"] == late["nav"] and baseline["side"] == late["side"]
            pairs[f"{l}/{d}"].append((i, before, stats(late)))
    return pairs


def avg(items):
    return {k: float(np.mean([row[k] for row in items])) for k in DIMS}


def gain(rows):
    return float(np.mean([b["loss"] - a["loss"] for _,a,b in rows]))


def freeze(path, output):
    pairs = scenarios(path, "fit")
    gains = {k:gain(rows) for k,rows in pairs.items()}
    plans = {k:v>1e-9 for k,v in gains.items()}
    record = dict(early=plans,calibration_gain=gains,
                  study_sha256=hashlib.sha256((Path(__file__).parent/"PROTOCOL.md").read_bytes()).hexdigest())
    output.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("Fitted decisions",plans)


def score(path, frozen, output):
    pairs = scenarios(path,"test")
    early = json.loads(frozen.read_bytes())["early"]
    r = np.mean(list(early.values()))
    overall = defaultdict(list)
    layouts = defaultdict(lambda:defaultdict(list))
    strata = {}
    for key, rows in pairs.items():
        oracle = gain(rows)>1e-9
        local = defaultdict(list)
        for i,a,b in rows:
            match_rate = {k:r*a[k]+(1-r)*b[k] for k in DIMS}
            for mode,x in (("early",a),("late",b),("scheduled",a if early[key] else b),
                           ("matched_early_probability",match_rate),("test_oracle",a if oracle else b)):
                overall[mode].append(x)
                local[mode].append(x)
                layouts[mode][i].append(x)
        strata[key]=dict(early=early[key],test_gain=gain(rows),metrics={m:avg(v) for m,v in local.items()},
                         lose=sum(max(0,a["correct"]-b["correct"]) for _,a,b in rows),
                         gain=sum(max(0,b["correct"]-a["correct"]) for _,a,b in rows))
    by_layout = {m:{i:avg(items) for i,items in layout.items()} for m,layout in layouts.items()}
    rng=np.random.default_rng(1863701201)
    layout_ids=np.arange(12).reshape(4,3)
    sample=np.stack([rng.choice(layout_ids[:,k],(10000,4),replace=True) for k in range(3)],axis=2).reshape(10000,12)
    pairwise = {}
    for other in overall:
        diff=np.array([by_layout[other][i]["loss"]-by_layout["scheduled"][i]["loss"] for i in range(12)])
        pairwise[other] = dict(mean=float(diff.mean()),ci95=np.quantile(diff[sample].mean(axis=1),[.025,.975]).tolist())
    summary={m:avg(items) for m,items in overall.items()}
    result=dict(calibration_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),methods=summary,
                strata=strata, by_layout=by_layout, paired=pairwise,scheduled_early_probability=float(r),
                count_equivalent_jobs=len(overall["scheduled"]),test_conditions=12,independent_layouts=12)
    output.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,indent=1))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score")); cli.add_argument("native",type=Path)
    cli.add_argument("frozen",type=Path); cli.add_argument("out",type=Path,nargs="?")
    args=cli.parse_args()
    if args.mode=="freeze":freeze(args.native,args.frozen)
    else:score(args.native,args.frozen,args.out)
