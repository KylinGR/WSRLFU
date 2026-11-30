"""Independent audit over all native branches and 20-ms motor hashes, reusable from the public archive."""
from pathlib import Path
from collections import Counter
from itertools import product
import argparse
import hashlib
import json
import statistics
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PATHS=("s_pass","s_wait","s_descend")
KINDS=("initial","front","side")


def check(folder, n=60):
    counts=Counter()
    diffs={k:[] for k in KINDS}
    settings=set()
    summaries=Counter()
    for i in range(n):
        rows={}
        pngs={}
        hashes={}
        cfg={}
        for g,c,path in product(range(2),range(2),PATHS):
            p=folder/f"{i:03}_{g}_{c}"/path
            r=json.loads((p/"episode.json").read_bytes())
            cfg[g,c]=r["config"]
            rec={x["kind"]:x for x in r["receipts"]}
            rows[g,c,path]=rec
            assert r["executor"]==path and r["first"]=="side"
            assert r["config"]["shutter"]==g and r["config"]["cargo"]==c
            counts["runs"]+=1
            counts["completed"]+=int(r["completed"]);counts["core_failed"]+=int(r["core"]!=0)
            for k,entry in rec.items():
                if entry["turned"]:
                    array=np.array(Image.open(p/(k+".png")).convert("RGB"))
                    assert hashlib.sha256(array.tobytes()).hexdigest()==entry["raw_sha"]
                    counts["png_verified"]+=1
                    if k in KINDS:
                        counts[k+"_bought"]+=1
                        counts[k+"_with_cargo_mesh"]+=int(any(entry["source_pixels"][:2]))
                    if path==PATHS[0] and k in KINDS:
                        pngs[g,c,k]=array
            if (p/"prefix.json").exists():
                tr=json.loads((p/"prefix.json").read_bytes())
                hashes[g,c,path]=tr["checkpoints"]
                settings.add(json.dumps([tr["optical_extent"],tr["rendering_fractions"],tr["optical_center"]],sort_keys=True))
        for c in (0,1):
            left=dict(cfg[0,c]);right=dict(cfg[1,c])
            left.pop("shutter");right.pop("shutter")
            assert abs(right.pop("wing_x")-left.pop("wing_x")+2.92)<1e-10 and left==right
        for g in (0,1):
            left=dict(cfg[g,0]);right=dict(cfg[g,1]);left.pop("cargo");right.pop("cargo")
            assert left==right
        for k in KINDS:
            if all((g,c,k) in pngs for g,c in product(range(2),range(2))):
                vals=[int(np.any(pngs[0,c,k]!=pngs[1,c,k],axis=2).sum()) for c in range(2)]
                assert vals[0]==vals[1] or any(np.any(pngs[g,0,k]!=pngs[g,1,k]) for g in (0,1))
                diffs[k]+=vals
                counts[k+"_four_equal"]+=int(all(np.array_equal(pngs[0,0,k],pngs[g,c,k]) for g,c in product(range(2),range(2))))
                counts[k+"_both_cargo_pairs_equal"]+=int(all(np.array_equal(pngs[g,0,k],pngs[g,1,k]) for g in (0,1)))
                counts[k+"_both_shutter_pairs_differ"]+=int(all(n_pix>0 for n_pix in vals))
            counts[k+"_twelve_acquisitions"]+=int(all(k in rec and rec[k]["turned"] for rec in rows.values()))
            pose=[(rec[k]["pose_sha"],rec[k]["time"]) for rec in rows.values() if k in rec and rec[k]["turned"]]
            counts[k+"_pose_time_equal_12"]+=int(len(pose)==12 and len(set(pose))==1)
            for g,c in product(range(2),range(2)):
                shas=[rows[g,c,path].get(k,{}).get("raw_sha") for path in PATHS]
                counts[k+"_within_world_three_paths_equal"]+=int(None not in shas and len(set(shas))==1)
        for cutoff in ("before_side_motion","before_continuation"):
            checkpoint=[(v[cutoff]["sha"],v[cutoff]["ticks"],v[cutoff]["time"]) for v in hashes.values() if cutoff in v]
            counts[cutoff+"_motor_equal_12"]+=int(len(checkpoint)==12 and len(set(checkpoint))==1)
        for g,c in product((0,1),(0,1)):
            rec=rows[g,c,PATHS[0]].get("side")
            if rec and rec["turned"]:
                f=rec["f"]
                marker=f[4]>=15 if f[2]==1 else f[2]>=2 and f[3]>=7 and f[4]>=max(7,.022*f[3]**2)
                summaries[f'shutter{g}_bit{int(marker)}']+=1
    return dict(n=n,counts=dict(counts),side_bit_counts=dict(summaries),settings=[json.loads(s) for s in sorted(settings)],
                pixel_diffs={k:dict(n=len(a),minimum=min(a),median=statistics.median(a),maximum=max(a)) if a else None for k,a in diffs.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("--n",type=int,default=60);args=p.parse_args()
    print(json.dumps(check(args.folder,args.n),indent=2,sort_keys=True))
