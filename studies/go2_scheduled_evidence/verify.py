"""Recalculate Go2 scores and physically rerender a balanced subset with a second controller."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIZES = {"fit":6,"test":12}
SEEDS = {"fit":1863501201,"test":1863601201,"offgrid":1863801201}
LEADS = (24,31,38,45)
LAGS = (0,4,8,12)
KEYS = ("active","complete","correct","elapsed","loss","open","reads","unsupported")


def h(data):
    return sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":")).encode()


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-8)


def inspect_row(row, split, idx, wing, lead, lag, counts):
    assert (row["split"],row["layout"],row["wing"],row["lead"],row["lag"]) == (split,idx,wing,lead,lag)
    assert row["seed"] == SEEDS[split]+idx
    close(row["release"]-row["decision"],lead)
    active = row["side"] == 1
    assert row["side"] in (-1,0,1)
    assert (row["route"],row["source"]) == (("descend",0) if active else ("pass",-1))
    desired = (["read0","side"] if lag == 0 else ["side"]) + (["read0"] if lag and active else []) + [row["route"]]
    assert [event["a"] for event in row["events"]] == desired
    nr = 0
    for ev in row["events"]:
        if ev["a"] == "read0":
            nr += 1
            assert ev["stage"] == ("front" if lag==0 else "side") and ev["value"] == 1
            start,end = ev["elapsed"][:2]
            close(end-start,lag)
            assert start >= row["decision"]-1e-7
    counts["trajectories"] += 1
    counts["no_side_symbol"] += row["side"] == -1
    counts["inactive"] += not active
    counts["unserved"] += not row["served"]
    if row["reason"]:
        counts["sim_" + row["reason"]] += 1
    receipts = row["receipt"]
    if receipts:
        assert active and set((r["cargo"],r["open"]) for r in receipts) == set(product((0,1),repeat=2))
        assert len(receipts)==4
    observed = []
    for signal in receipts:
        cargo, opened = signal["cargo"],signal["open"]
        assert len(signal["sha"])==64 and signal["y"] in (-1,0,1)
        if not opened:
            assert signal["pixel_count"]==0 and signal["y"]==-1 and not signal["eligible"]
            counts["covered_negative_frames"]+=1
            continue
        pixels = signal["pixel_count"]
        assert signal["eligible"] == (pixels>=20 and abs(row["terminal_rail"])<.1)
        counts["open_frames"] += 1
        verified = signal["eligible"] and row["served"] and signal["y"] == cargo
        if signal["y"]==-1:
            counts["open_no_reading"]+=1
            status = "open"
        elif verified:
            counts["verified_frames"]+=1
            status = "correct"
        else:
            counts["unsupported_frames"]+=1
            counts["wrong_decoded_name"] += signal["y"] != cargo
            counts["candidate_on_invalid_physical_receipt"] += not signal["eligible"]
            counts["candidate_on_unfinished_patrol"] += not row["served"]
            status = "unsupported"
        observed.append(status)
    if not observed:
        observed=["open" if active else "inactive"]*2
    assert len(observed)==2
    tallies=Counter(observed)
    elapsed=row["elapsed"]
    price=elapsed+8*nr+(90*tallies["open"]+180*tallies["unsupported"])/2
    return np.array((active,row["served"],tallies["correct"]/2,elapsed,price,tallies["open"]/2,nr,tallies["unsupported"]/2))


def scores(native,frozen,official):
    all_rows={}; stage_counts={}; gains={}; changes={}; rawkeys=[]; data={}
    for split,n in SIZES.items():
        subset={}; counts=Counter(); rows={}
        paths=list((native/split).glob("*/*.json"))
        assert len(paths)==n*2*4*4
        for i,g,t,d in product(range(n),(0,1),LEADS,LAGS):
            path=native/split/f"{i:02d}_{g}"/f"lead{t}_lag{d}.json"
            raw=path.read_bytes()
            row=json.loads(raw)
            key=(split,i,g,t,d)
            rawkeys.append((list(key),h(raw)))
            all_rows[key]=row
            subset[i,g,t,d]=inspect_row(row,*key,counts)
        for i,g,t in product(range(n),(0,1),LEADS):
            early=all_rows[split,i,g,t,0]
            for d in LAGS[1:]:
                late=all_rows[split,i,g,t,d]
                same=("decision","front","nav","side","release","seed","route")
                assert all(early[k]==late[k] for k in same)
                if early["side"]!=1:
                    assert all(early[k]==late[k] for k in ("track","carriage","elapsed","receipt","served"))
                counts["matched_early_late_prefixes"]+=1
        gains[split]={}
        for t,d in product(LEADS,LAGS[1:]):
            pairs=[(subset[i,g,t,0],subset[i,g,t,d]) for i,g in product(range(n),(0,1))]
            a,b=(np.asarray(xs) for xs in zip(*pairs))
            gains[split][f"{t}/{d}"]=float((b[:,4]-a[:,4]).mean())
            rows[t,d]=(a,b)
            if split=="test":
                key=f"{t}/{d}"
                changes[key]=dict(lost=float(np.maximum(a[:,2]-b[:,2],0).sum()),
                                gained=float(np.maximum(b[:,2]-a[:,2],0).sum()))
                close(changes[key]["lost"],official["strata"][key]["lose"])
                close(changes[key]["gained"],official["strata"][key]["gain"])
        data[split]=rows
        stage_counts[split]=dict(sorted(counts.items()))
    assert set(gains["fit"])==set(frozen["early"])==set(frozen["calibration_gain"])
    for k,v in gains["fit"].items():
        close(v,frozen["calibration_gain"][k])
        assert (v>1e-9)==frozen["early"][k]
    r=np.mean(list(frozen["early"].values()))
    values=defaultdict(list)
    for (t,d),(a,b) in data["test"].items():
        k=f"{t}/{d}"; c=gains["test"][k]
        close(c,official["strata"][k]["test_gain"])
        assert frozen["early"][k]==official["strata"][k]["early"]
        modes={"early":a,"late":b,"scheduled":a if frozen["early"][k] else b,
               "matched_early_probability":a*r+b*(1-r),"test_oracle":a if c>1e-9 else b}
        for mode,x in modes.items():
            values[mode].append(x.reshape(12,2,len(KEYS)))
            close(x.mean(axis=0),[official["strata"][k]["metrics"][mode][m] for m in KEYS])
    per={}
    for mode, runs in values.items():
        x=np.array(runs)
        assert x.shape==(12,12,2,8)
        overall=x.mean(axis=(0,1,2))
        close(overall,[official["methods"][mode][m] for m in KEYS])
        per[mode]=x.mean(axis=(0,2))[:,4]
        for i in range(12):
            close(x[:,i,:,:].mean(axis=(0,1)),[official["by_layout"][mode][str(i)][m] for m in KEYS])
    rng=np.random.default_rng(1863701201)
    boot=np.empty((10000,4,3),int)
    for k in range(3):
        boot[:,:,k]=rng.choice(range(k,12,3),size=(10000,4))
    for mode, loss in per.items():
        delta=loss-per["scheduled"]; sample=delta[boot].mean(axis=(1,2))
        close(np.percentile(sample,[2.5,97.5]),official["paired"][mode]["ci95"])
        close(delta.mean(),official["paired"][mode]["mean"])
    return all_rows,dict(split_audits=stage_counts,source_trajectory_manifest_sha256=h(encoded(rawkeys)),
        calibration_schedule_size=len(frozen["early"]), transferred_strict_choices=sum(
        (gains["test"][k]>1e-9)==frozen["early"][k] for k in frozen["early"]),
        methods_compared=len(per),heldout_mean_layout_endpoint_checks=5*12*8,
        heldout_mean_condition_endpoint_checks=5*12*8, paired_stratified_bootstrap_resamples=len(boot),
        stratum_capture_transitions=changes)


def setup():
    global sim,driver
    sys.path.insert(0,str(HERE.parent/"priced_archive_patrol"))
    import native_run as driver
    driver.original.BASE.update(SEEDS)
    sim=driver.PricedPatrol()


def native_row(args):
    key,reference=args;split,i,w,lead,lag=key
    from PIL import Image
    from optics import features, decode, preview
    config=driver.original.spec(split,i,w,0,"fixed_optics")
    assert config["height"]==(2.4,2.7,3.0)[i%3]
    config["lead"]=float(lead)
    def control(stage, observation, archive, nroot, nside):
        if stage=="front":
            return "read0" if lag==0 and not archive else "side"
        if observation!=1:
            return "pass"
        return "descend" if archive else "read0"
    with TemporaryDirectory() as tmp:
        src=Path(tmp)
        run=sim.execute(config,control,lambda s:1,(0,lag),src,keep=True)
        for field,value in run.items():
            assert json.loads(json.dumps(value))==reference[field],(key,field)
        motion=np.load(src/"motion.npz")
        assert h(motion["track"].tobytes())==reference["track"]
        assert h(motion["rail"].tobytes())==reference["carriage"]
        maskchecks=rgbchecks=navchecks=0
        for kind,sha in reference["nav"]:
            if sha is None:continue
            a=np.asarray(Image.open(src/(kind+".png")))
            assert h(a.tobytes())==sha
            if kind in ("front","side"):
                assert int(preview(features(a)))==reference[kind]
            navchecks+=1
        if run["receipt"]:
            pose=next(pose for r,(_,pose,_) in zip(sim.receipts,sim._audit_poses) if r["kind"]=="cargo")
            camera=next(cam for r,(cam,_,_) in zip(sim.receipts,sim._audit_poses) if r["kind"]=="cargo")
            sim.d.qpos[:]=pose
            driver.mj.mj_forward(sim.model,sim.d)
            for cargo, geom in enumerate(("corrugated_carton","green_drum")):
                for n, item in enumerate(("corrugated_carton","green_drum")):
                    sim.model.geom(item).rgba[3]=int(n==cargo)
                sim.render.enable_segmentation_rendering()
                sim.render.update_scene(sim.d,camera=camera)
                segmented=sim.render.render().copy()
                sim.render.disable_segmentation_rendering()
                obj=sim.model.geom(geom).id; typ=int(driver.mj.mjtObj.mjOBJ_GEOM)
                counted=int(((segmented[:,:,0]==obj)&(segmented[:,:,1]==typ)).sum())
                for opened in (0,1):
                    f=next(v for v in run["receipt"] if (v["cargo"],v["open"])==(cargo,opened))
                    rgb=np.asarray(Image.open(src/f"panel_{cargo}_{opened}.png"))
                    assert h(rgb.tobytes())==f["sha"] and int(decode(features(rgb)))==f["y"]
                    assert f["pixel_count"]==(counted if opened else 0)
                    assert f["eligible"]==bool(opened and counted>=20 and abs(pose[sim.rail])<.1)
                    rgbchecks+=1
                maskchecks+=1
    return dict(rgb=rgbchecks,masks=maskchecks,nav=navchecks)


def sample(all_rows):
    chosen=set()
    for split in SIZES:
        for k in range(12):
            i=k%SIZES[split]
            for w in (0,1):
                chosen.add((split,i,w,LEADS[k%4],LAGS[(k//3+w)%4]))
        adverse={}
        for key,r in sorted(all_rows.items()):
            if key[0]!=split:continue
            for receipt in r["receipt"]:
                if not receipt["open"]:continue
                if receipt["y"]==-1:adverse.setdefault("no_signal",key)
                if receipt["y"]>=0 and not receipt["eligible"]:adverse.setdefault("invalid",key)
                if receipt["y"]>=0 and not r["served"]:adverse.setdefault("unfinished",key)
        chosen.update(adverse.values())
    return sorted(chosen)


def offgrid(args):
    leads=(28,33,36,41); waits=(2,6,10,14); n=9
    path=HERE/"offgrid_frozen.json"
    lock=json.loads(path.read_bytes())
    actual=json.loads((HERE/"offgrid_results.json").read_bytes())
    for filename in ("offgrid_protocol.sha256","offgrid_implementation.sha256"):
        expected,member=(HERE/filename).read_text().split()
        assert h((ROOT/member).read_bytes())==expected
    assert lock["study_sha256"]==h((HERE/"OFF_GRID.md").read_bytes()) and lock["seed"]==SEEDS["offgrid"]
    assert actual["frozen_sha256"]==h(path.read_bytes())
    assert set(LEADS).isdisjoint(leads) and set(LAGS).isdisjoint(waits)
    paths=list((args.native/"offgrid").glob("*/*.json"))
    assert len(paths)==360
    if args.check_original_chronology:
        assert path.stat().st_mtime_ns < min(f.stat().st_mtime_ns for f in paths)
    calib={}; meter=Counter()
    for i,g,l,d in product(range(6),(0,1),LEADS,LAGS):
        f=args.native/"fit"/f"{i:02d}_{g}"/f"lead{l}_lag{d}.json"
        calib[i,g,l,d]=inspect_row(json.loads(f.read_bytes()),"fit",i,g,l,d,meter)[4]
    diffs=sorted({l-d for l,d in product(LEADS,LAGS[1:])})
    thresholds=[diffs[0]-1,diffs[-1]+1]+[(a+b)*.5 for a,b in zip(diffs,diffs[1:])]
    fits={}
    prices={(l,d):np.mean([calib[i,g,l,d]-calib[i,g,l,0] for i,g in product(range(6),(0,1))])
            for l,d in product(LEADS,LAGS[1:])}
    for t in thresholds:
        items=[calib[i,g,l,0 if l-d<=t else d] for i,g,l,d in product(range(6),(0,1),LEADS,LAGS[1:])]
        fits[t]=float(np.mean(items))
    assert set(fits)==set(map(float,lock["loss_by_cut"]))
    for k,v in lock["loss_by_cut"].items():
        close(v,fits[float(k)])
    cutoff=min(fits,key=lambda k:(round(fits[k],10),k));close(cutoff,lock["cutoff"])
    counts=Counter(); meta=[]; extracted={}; rows={}
    for i,g,l,d in product(range(n),(0,1),leads,(0,*waits)):
        key=("offgrid",i,g,l,d); f=args.native/"offgrid"/f"{i:02d}_{g}"/f"lead{l}_lag{d}.json"
        raw=f.read_bytes(); row=json.loads(raw); rows[key]=row
        extracted[i,g,l,d]=inspect_row(row,*key,counts)
        meta.append((list(key),h(raw)))
    access={}; decisions=Counter()
    for l,d in product(leads,waits):
        key=f"{l}/{d}"
        nn=min(prices,key=lambda r:((r[0]-l)**2+(r[1]-d)**2,r[0],r[1]))
        pred=dict(margin=l-d<=cutoff,nearest=bool(prices[nn]>1e-9),closest_schedule=f"{nn[0]}/{nn[1]}")
        assert pred==lock["predictions"][key]
        a=np.array([extracted[i,g,l,0] for i,g in product(range(n),(0,1))])
        b=np.array([extracted[i,g,l,d] for i,g in product(range(n),(0,1))])
        for i,g in product(range(n),(0,1)):
            early=rows["offgrid",i,g,l,0]; late=rows["offgrid",i,g,l,d]
            assert all(early[k]==late[k] for k in ("nav","side","front","release","route","decision"))
            if early["side"]!=1:
                assert all(early[k]==late[k] for k in ("track","carriage","elapsed","receipt","served"))
            counts["matched_early_late_prefixes"]+=1
        gain=float((b[:,4]-a[:,4]).mean());mode=gain>1e-9
        cell=actual["cells"][key]
        assert cell["actual_early"]==mode
        for k,v in pred.items():assert cell[k]==v
        close(cell["gain_from_early"],gain)
        for label,m in (("early",a),("late",b)):
            close([cell[label][k] for k in KEYS],m.mean(axis=0))
        access[key]=(a,b,pred,mode)
        for family in ("margin","nearest"):
            decisions[family]+=int(mode==pred[family])
    assert dict(decisions)==actual["right"]
    random=np.mean([v[2]["margin"] for v in access.values()])
    scores=defaultdict(list)
    for key,(a,b,pred,oracle) in access.items():
        strategies=dict(early=a,late=b,margin=a if pred["margin"] else b,nearest=a if pred["nearest"] else b,
                        matched_rate=random*a+(1-random)*b,oracle=a if oracle else b)
        for method,x in strategies.items():scores[method].append(x.reshape(n,2,len(KEYS)))
    rng=np.random.default_rng(SEEDS["offgrid"]+10000)
    sample=np.stack([rng.choice(range(k,n,3),size=(10000,3)) for k in range(3)],axis=2)
    base=np.array(scores["margin"])[:,:,:,4].mean(axis=(0,2))
    for mode,vs in scores.items():
        values=np.asarray(vs)
        close(values.mean(axis=(0,1,2)),[actual["methods"][mode][k] for k in KEYS])
        deltas=values[:,:,:,4].mean(axis=(0,2))-base
        c=actual["compared_to_margin"][mode]
        close(deltas,c["by_layout"]);close(deltas.mean(),c["mean"])
        close(np.quantile(deltas[sample].mean(axis=(1,2)),[.025,.975]),c["ci95"])
    keys={("offgrid",i,w,leads[(i+w)%4],(0,*waits)[(i+w)%5]) for i,w in product(range(n),(0,1))}
    failures={}
    for key,row in sorted(rows.items()):
        for s in row["receipt"]:
            if s["open"] and s["y"]>=0 and not s["eligible"]:failures.setdefault("bad_receipt",key)
            if s["open"] and s["y"]>=0 and not row["served"]:failures.setdefault("incomplete",key)
            if s["open"] and s["y"]<0:failures.setdefault("unsigned",key)
    keys=sorted(keys|set(failures.values()))
    out=dict(source_manifest_sha256=h(encoded(meta)),observed_counts=dict(sorted(counts.items())),
             calibration_thresholds_verified=len(thresholds),cutoff=cutoff,
             correctly_predicted=dict(decisions),scored_methods=len(scores),tested_strata=len(access),
             original_fit_new_layout_seeds_disjoint=set(range(SEEDS["fit"],SEEDS["fit"]+6)).isdisjoint(
                    range(SEEDS["offgrid"],SEEDS["offgrid"]+n)),
             same_grid_test_new_layout_seeds_disjoint=set(range(SEEDS["test"],SEEDS["test"]+12)).isdisjoint(
                    range(SEEDS["offgrid"],SEEDS["offgrid"]+n)))
    if args.recorded_only:
        out['cold_physics']={'run':False}
    else:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
            replay=list(pool.map(native_row,[(k,rows[k]) for k in keys]))
        out['cold_physics']=dict(trajectories=len(keys),identical_navigation_rgbs=sum(x["nav"] for x in replay),
                       identical_terminal_rgbs=sum(x["rgb"] for x in replay),
                       segmentation_maps_recomputed=sum(x["masks"] for x in replay),subset=keys)
    args.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("native",type=Path);ap.add_argument("output",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--check-original-chronology",action="store_true",
                    help="Assert that original calibration finishes before the freeze, and all test files postdate it.")
    ap.add_argument("--recorded-only", action="store_true",
                    help="Recalculate all recorded outcomes and skip fresh physics integrations.")
    ap.add_argument("--offgrid",action="store_true",help="Validate the additional 360 fresh integrations and frozen scalar timing rule.")
    args=ap.parse_args()
    if args.offgrid:
        return offgrid(args)
    for filename in ("protocol.sha256","acquisition.sha256","scoring.sha256"):
        checksum, member=(HERE/filename).read_text().split()
        assert checksum==h((ROOT/member).read_bytes())
    lock=HERE/"frozen.json"
    frozen=json.loads(lock.read_bytes())
    summary=json.loads((HERE/"results.json").read_bytes())
    assert frozen["study_sha256"]==h((HERE/"PROTOCOL.md").read_bytes())
    assert summary["calibration_sha256"]==h(lock.read_bytes())
    if args.check_original_chronology:
        assert max(p.stat().st_mtime_ns for p in (args.native/"fit").glob("*/*.json")) < lock.stat().st_mtime_ns
        assert min(p.stat().st_mtime_ns for p in (args.native/"test").glob("*/*.json")) > lock.stat().st_mtime_ns
    rows,out=scores(args.native,frozen,summary)
    if args.recorded_only:
        out['cold_physics']={'run':False}
    else:
        keys=sample(rows)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
            rerun=list(pool.map(native_row,[(k,rows[k]) for k in keys]))
        out["cold_physics"]=dict(trajectories=len(keys),subset=keys,identical_navigation_rgbs=sum(r["nav"] for r in rerun),
            identical_terminal_rgbs=sum(r["rgb"] for r in rerun),segmentation_maps_recomputed=sum(r["masks"] for r in rerun),
            identical_robot_paths=len(keys),identical_carriage_paths=len(keys))
    args.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
