"""Test an empirical deadline-margin rule on genuinely unseen schedules and layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import score

LEADS = (28,33,36,41)
DELAYS = (2,6,10,14)
LAYOUTS = 9
SEED = 1863801201


def register(native, dest):
    fit = score.scenarios(native, "fit")
    keys = {k:tuple(map(int,k.split("/"))) for k in fit}
    margins = sorted({l-d for l,d in keys.values()})
    thresholds = [margins[0]-1]+[(a+b)/2 for a,b in zip(margins,margins[1:])]+[margins[-1]+1]
    losses = {}
    for t in thresholds:
        vals = []
        for k,pairs in fit.items():
            l,d=keys[k]
            vals.extend((a if l-d <= t else b)["loss"] for _,a,b in pairs)
        losses[t]=float(np.mean(vals))
    cutoff=min(losses,key=lambda t:(round(losses[t],10),t))
    predictions={}
    for l,d in itertools.product(LEADS,DELAYS):
        best=min(keys,key=lambda k:((l-keys[k][0])**2+(d-keys[k][1])**2,*keys[k]))
        predictions[f"{l}/{d}"]=dict(margin=l-d<=cutoff,nearest=score.gain(fit[best])>1e-9,closest_schedule=best)
    out=dict(cutoff=cutoff, loss_by_cut=losses,predictions=predictions,seed=SEED,
             study_sha256=hashlib.sha256((Path(__file__).parent/"OFF_GRID.md").read_bytes()).hexdigest())
    dest.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("Frozen threshold",cutoff,"s",sum(p["margin"] for p in predictions.values()),"/ 16 early")


def start_native():
    import run
    run.SEEDS["offgrid"]=SEED
    run.start()


def acquire(native, frozen, workers):
    import run
    plans=json.loads(frozen.read_bytes())
    assert plans["seed"]==SEED and len(plans["predictions"])==16
    jobs=[(native,"offgrid",i,g,l,d) for i,g,l,d in itertools.product(range(LAYOUTS),(0,1),LEADS,(0,*DELAYS))]
    with ProcessPoolExecutor(workers,initializer=start_native) as pool:
        for i,_ in enumerate(pool.map(run.branch,jobs),1):
            if i%40==0:print(i,len(jobs),flush=True)


def evaluate(native,frozen,dest):
    pred=json.loads(frozen.read_bytes())["predictions"]
    ratio=np.mean([p["margin"] for p in pred.values()])
    overall={m:[] for m in ("margin","nearest","early","late","matched_rate","oracle")}
    cells={}
    assert len(list((native/"offgrid").glob("*/*.json")))==360
    for l,d in itertools.product(LEADS,DELAYS):
        key=f"{l}/{d}"
        pairs=[]
        for i,g in itertools.product(range(LAYOUTS),(0,1)):
            folder=native/"offgrid"/f"{i:02d}_{g}"
            raw=[json.loads((folder/f"lead{l}_lag{delay}.json").read_bytes()) for delay in (0,d)]
            assert raw[0]["nav"]==raw[1]["nav"] and raw[0]["side"]==raw[1]["side"]
            pairs.append((i,*map(score.stats,raw)))
        gain=score.gain(pairs); best=gain>1e-9
        cells[key]=dict(**pred[key],actual_early=best,gain_from_early=gain,
                        early=score.avg([a for _,a,_ in pairs]),late=score.avg([b for _,_,b in pairs]))
        for i,a,b in pairs:
            for mode in overall:
                if mode=="matched_rate":val={k:ratio*a[k]+(1-ratio)*b[k] for k in score.DIMS}
                elif mode in ("margin","nearest"):val=a if pred[key][mode] else b
                else:val=a if mode=="early" or (mode=="oracle" and best) else b
                overall[mode].append((i,val))
    methods={k:score.avg([v for _,v in rows]) for k,rows in overall.items()}
    comparisons={}
    ids=np.arange(LAYOUTS).reshape(3,3)
    rng=np.random.default_rng(SEED+10000)
    boot=np.stack([rng.choice(ids[:,k],(10000,3)) for k in range(3)],axis=2).reshape(10000,9)
    for mode in overall:
        deltas=np.array([np.mean([row["loss"]-base["loss"] for (j,row),(_,base) in zip(overall[mode],overall["margin"]) if j==i]) for i in range(LAYOUTS)])
        comparisons[mode]=dict(by_layout=deltas.tolist(),mean=float(deltas.mean()),ci95=np.quantile(deltas[boot].mean(axis=1),[.025,.975]).tolist())
    result=dict(cells=cells,methods=methods,compared_to_margin=comparisons,
                right={mode:sum(c[mode]==c["actual_early"] for c in cells.values()) for mode in ("margin","nearest")},
                independent_layouts=LAYOUTS,frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    dest.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(result["right"],json.dumps(methods,indent=1))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["register","acquire","evaluate"])
    p.add_argument("native",type=Path);p.add_argument("frozen",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--workers",type=int,default=8);a=p.parse_args()
    if a.mode=="register":register(a.native,a.frozen)
    if a.mode=="acquire":acquire(a.native,a.frozen,a.workers)
    if a.mode=="evaluate":evaluate(a.native,a.frozen,a.out)
