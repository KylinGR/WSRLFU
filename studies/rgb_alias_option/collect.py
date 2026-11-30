from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/"rgb_alias_patrol"
sys.path.insert(0,str(OLD))
from native import AliasScene,scripted,spec
from trace_test import LoggedScene

PATHS=("pass","wait","descend")
N={"fit":18,"test":60}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p):
    for k,v in json.loads(p.read_bytes())["files"].items():
        assert sha(ROOT/k)==v,k

class DirectScene(LoggedScene):
    def mark(self,name,success=None):
        super().mark(name,success)
        if name in ("first_pass","first_wait","first_descend"):
            self.prefixes["before_direct_motion"]=dict(ticks=self.ticks,sha=self.motor_hash.hexdigest(),time=self.d.time)
            self.log_enabled=False

def boot():
    global sim
    sim=DirectScene()

def run(cell):
    split,i,g,c=cell
    config=spec(split,i,g,c,"fixed_optics")
    for path in PATHS:
        folder=HERE/(split+"_direct")/f"{i:03}_{g}_{c}"/path
        if (folder/"episode.json").exists():continue
        folder.mkdir(exist_ok=True,parents=True)
        row,track=sim.run_branch(config,scripted(path),folder)
        row["executor"]=path
        for rec,(_,pose,_) in zip(row["receipts"],sim._audit_poses):
            rec["pose_sha"]=hashlib.sha256(pose.tobytes()).hexdigest()
        np.savez_compressed(folder/"motion.npz",track=track,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=folder/"episode.tmp";tmp.write_text(json.dumps(row,separators=(",",":"))+"\n");tmp.replace(folder/"episode.json")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=N);p.add_argument("--workers",type=int,default=28);a=p.parse_args()
    check(HERE/"acquisition_lock.json")
    if a.split=="test":check(HERE/"assessment_lock.json")
    with ProcessPoolExecutor(a.workers,initializer=boot) as ex:
        for _ in ex.map(run,product([a.split],range(N[a.split]),(0,1),(0,1))):pass
if __name__=="__main__":main()
