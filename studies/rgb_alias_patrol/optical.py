"""Read saved native images, independently recompute their digests and compare pixels."""
from pathlib import Path
from itertools import product
import argparse
import hashlib
import json
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PATHS=("s_pass","s_wait","s_descend")
KINDS=("initial","front","side")


def stage(read):
    if read is None or not read["turned"]:
        return None
    return read["raw_sha"]


def audit(folder, n, full=True):
    paths=PATHS if full else ("s_wait",)
    counts={k:0 for k in ("complete_prefix_sets","front_prefix_four_equal","side_cargo_equal_both_shutters","side_shutter_diff_both_cargos","side_pose_four_equal","initial_front_pose_four_equal","early_sources_with_item","early_acquired","inconsistent_path_prefix","complete_worlds","prefix_times_four_equal")}
    detail=[]
    for i in range(n):
        rows={}
        im={}
        for gate,cargo,path in product((0,1),(0,1),paths):
            loc=folder/f"{i:03}_{gate}_{cargo}"/path
            r=json.loads((loc/"episode.json").read_bytes())
            d={x["kind"]:x for x in r["receipts"]}
            counts["complete_worlds"]+=int(r["completed"])
            for k in KINDS:
                rec=d.get(k)
                if stage(rec) is None:
                    continue
                img=np.asarray(Image.open(loc/(k+".png")).convert("RGB"))
                assert hashlib.sha256(img.tobytes()).hexdigest()==rec["raw_sha"]
                counts["early_acquired"]+=1
                counts["early_sources_with_item"]+=int(sum(rec["source_pixels"][:2])>0 or rec["time"]>=r["decision"]+r["config"]["lead"])
                if path==paths[0]:
                    im[gate,cargo,k]=img
            rows[gate,cargo,path]=d
        def get(g,c,path,k,attr="raw_sha"):
            r=rows[g,c,path].get(k)
            return None if stage(r) is None else r[attr]
        def groups(k,attr="raw_sha"):
            return [get(g,c,paths[0],k,attr) for g,c in product((0,1),(0,1))]
        for g,c in product((0,1),(0,1)):
            for k in KINDS:
                prefix=[get(g,c,path,k) for path in paths]
                counts["inconsistent_path_prefix"]+=int(len(set(prefix))>1)
        gs={k:groups(k) for k in KINDS}
        complete=all(None not in v for v in gs.values())
        counts["complete_prefix_sets"]+=int(complete)
        counts["front_prefix_four_equal"]+=int(all(None not in gs[k] and len(set(gs[k]))==1 for k in ("initial","front")))
        counts["side_cargo_equal_both_shutters"]+=int(None not in gs["side"] and gs["side"][0]==gs["side"][1] and gs["side"][2]==gs["side"][3])
        counts["side_shutter_diff_both_cargos"]+=int(None not in gs["side"] and gs["side"][0]!=gs["side"][2] and gs["side"][1]!=gs["side"][3])
        for keys,name in ((("initial","front"),"initial_front_pose_four_equal"),(("side",),"side_pose_four_equal")):
            counts[name]+=int(all(None not in groups(k,"pose_sha") and len(set(groups(k,"pose_sha")))==1 for k in keys))
        counts["prefix_times_four_equal"]+=int(all(None not in groups(k,"time") and len(set(groups(k,"time")))==1 for k in KINDS))
        diff={}
        for k in KINDS:
            if (0,0,k) in im and (1,0,k) in im:
                diff[k]=int(np.any(im[0,0,k]!=im[1,0,k],axis=2).sum())
        detail.append(dict(i=i,shutter_pixel_differences_cargo0=diff,complete=complete,
                           side_bits=[int(side_visibility(rows[g,0,paths[0]].get("side"))) for g in (0,1)]))
    return dict(n=n,paths=paths,counts=counts,layouts=detail)


def side_visibility(receipt):
    if not receipt or not receipt["turned"]:
        return -1
    f=receipt["f"]
    if f[2]==1:
        return f[4]>=15
    return bool(f[2]>=2 and f[3]>=7 and f[4]>=max(7,.022*f[3]**2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("n",type=int)
    p.add_argument("--dev",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit(args.folder,args.n,not args.dev),indent=2))
