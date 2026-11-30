"""Audit full-resolution released arrays and the genuinely executed motion/control receipts."""
from pathlib import Path
from itertools import product
from collections import Counter
import hashlib,json,argparse
import numpy as np
from PIL import Image

NAMES=("forecast","signed","pass","wait","descend","s_pass","s_wait","s_descend")
def main(root):
    result=Counter()
    for i in range(36):
        quad={}
        for g,c in product(range(2),range(2)):
            cell=root/"raw"/f"{i:03}_{g}_{c}"
            table={};directions={}
            for name in NAMES:
                path=cell/name;z=json.loads((path/"episode.json").read_bytes())
                result["native_integrations"]+=1;result["native_completed"]+=int(z["completed"])
                rec={r["kind"]:r for r in z["receipts"]};table[name]=(z,rec)
                for k,r in rec.items():
                    if r["turned"]:
                        img=np.asarray(Image.open(path/(k+".png")).convert('RGB'))
                        assert hashlib.sha256(img.tobytes()).hexdigest()==r["raw_sha"]
                        result["png_hash_verified"]+=1
                        if k in ("initial","front","side"):
                            result["pre_release_frames"]+=1
                            result["pre_release_with_cargo_mesh"]+=int(any(r["source_pixels"][:2]))
                            result["mistimed_early_frames"]+=int(r["time"]>=z["decision"]+z["config"]["lead"])
                if name in ("forecast","signed"):
                    assert z["call_log"][0]["stage"]=="front" and z["call_log"][0]["act"]==z["first"]
                    result["live_dispatches"]+=1;result["live_callbacks"]+=len(z["call_log"])
                    directions[name]=z["first"]
                else:assert not z["call_log"]
            for ctr in ("signed","forecast"):
                z,r=table[ctr];path=("s_" if z["first"]=="side" else "")+z["continuation"];other,ref=table[path]
                assert z["config"]==other["config"] and z["time"]==other["time"] and z["decision"]==other["decision"]
                assert set(r)==set(ref)
                assert all((r[k]["raw_sha"],r[k]["source_pixels"],r[k]["time"],r[k]["pose_sha"])==(ref[k]["raw_sha"],ref[k]["source_pixels"],ref[k]["time"],ref[k]["pose_sha"]) for k in r)
                with np.load(cell/ctr/"motion.npz") as a,np.load(cell/path/"motion.npz") as b:
                    assert all(np.array_equal(a[k],b[k]) for k in ("track","carriage"))
                result["equal_to_independent_native_branch"]+=1
            root_motor=[json.loads((cell/n/"prefix.json").read_bytes())["checkpoints"].get("common_root") for n in NAMES]
            result["eight_motor_prefixes_equal_in_one_world"]+=int(root_motor[0] is not None and all(x==root_motor[0] for x in root_motor))
            quad[g,c]={k:table["s_pass"][1].get(k,{}).get("raw_sha") for k in ("initial","front","side")}
            same_early=all(table["forecast"][1].get(k,{}).get("raw_sha") is not None and table["forecast"][1][k]["raw_sha"]==table["signed"][1][k]["raw_sha"] for k in ("initial","front"))
            result["matched_images_changed_first_action"]+=int(same_early and directions["signed"]!=directions["forecast"])
        for k in ("initial","front"):
            vals=[o[k] for o in quad.values()];result[k+"_four_states_identical"]+=int(None not in vals and len(set(vals))==1)
        side=[quad[g,c]["side"] for g,c in product(range(2),range(2))]
        result["side_matches_across_cargo_distinguishes_wing_in_both"]+=int(None not in side and side[0]==side[1] and side[2]==side[3] and side[0]!=side[2])
    return dict(result)
if __name__=="__main__":
    pr=argparse.ArgumentParser();pr.add_argument("root",type=Path);a=pr.parse_args();print(json.dumps(main(a.root),indent=2,sort_keys=True))
