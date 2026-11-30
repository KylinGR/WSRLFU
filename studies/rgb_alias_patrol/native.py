"""Independent native alias test on a physically repositioned occluding wing."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "window_belief_search"
sys.path.insert(0, str(PARENT))
from physical import SideWindow, scripted, mj
from optics import preview, decode

BASE = {"dev":1540100001, "fit":1540200001, "test":1540300001}
N = {"dev":4,"fit":18,"test":60}
PATHS = ("s_pass","s_wait","s_descend")
VARIANTS = ("original","screen","balcony","fixed_optics")


def spec(split, i, shutter, cargo, design):
    seed = BASE[split] + i
    g = np.random.default_rng(seed)
    return dict(i=i, seed=seed, shutter=shutter, cargo=cargo, lead=31.,
                height=(2.4,2.7,3.)[i % 3],
                mu=float(g.uniform(.77,.92)), light=float(g.uniform(.37,.91)),
                offset=float(g.uniform(-.018,.018)), yaw=float(g.uniform(-.028,.028)),
                shelf_x=float(2.56 + g.uniform(-.025,.025)),
                wing_x=float((3.33 if shutter else 6.25) + g.uniform(-.035,.035)),
                design=design)


class AliasScene(SideWindow):
    def initialize(self, c):
        super().initialize(c)
        if c["design"] in ("screen","balcony","fixed_optics"):
            panel = self.model.geom("upper_opaque_shelf")
            # A stationary balcony panel between the frontal camera and movable wing.
            # The sideways stop remains on its right, with a clear line past its edge.
            panel.pos[:] = [c["shelf_x"]-.22,1.045,c["height"]+.18]
            panel.size[:] = [.94,.045,1.18]
            if c["design"] in ("balcony","fixed_optics"):
                panel.pos[0]=c["shelf_x"]+.20
                panel.size[0]=.52
            self.model_geom_update()
            if c["design"]=="fixed_optics":
                # MuJoCo derives clipping/fog ranges from auto scene bounds.
                # Give both indistinguishable control conditions the same fixed optics.
                self.model.stat.extent=14.
                self.model.stat.center[:]=[0.,1.,1.]

    def model_geom_update(self):
        pose = self.d.qpos.copy()
        vel = self.d.qvel.copy()
        drive = self.d.ctrl.copy()
        mj.mj_setConst(self.model,self.d)
        self.d.qpos[:] = pose
        self.d.qvel[:] = vel
        self.d.ctrl[:] = drive
        mj.mj_forward(self.model,self.d)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checklock(name):
    for k,v in json.loads((HERE / name).read_bytes())["files"].items():
        assert digest(ROOT / k) == v, k


def boot():
    global sim
    sim = AliasScene()


def one(job):
    split, i, shutter, cargo, design, paths = job
    c = spec(split,i,shutter,cargo,design)
    for tag in paths:
        p = HERE / (split+"_"+design) / f"{i:03d}_{shutter}_{cargo}" / tag
        if (p/"episode.json").is_file():
            continue
        p.mkdir(exist_ok=True,parents=True)
        row,track = sim.run_branch(c,scripted(tag),p)
        row["executor"] = tag
        for r,(_,pose,an) in zip(row["receipts"],sim._audit_poses):
            r["pose_sha"] = hashlib.sha256(pose.tobytes()).hexdigest()
        np.savez_compressed(p/"motion.npz",track=track,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=p/"episode.tmp"
        tmp.write_text(json.dumps(row,separators=(",",":"))+"\n")
        tmp.replace(p/"episode.json")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=N)
    parser.add_argument("--design",choices=VARIANTS,default="original")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--dev-path",choices=PATHS,default="s_wait")
    args=parser.parse_args()
    if args.split!="dev":
        checklock("acquisition_lock.json")
        lock=json.loads((HERE/"acquisition_lock.json").read_bytes())
        assert args.design==lock["design"]
        if args.split=="test":
            checklock("test_lock.json")
    paths=(args.dev_path,) if args.split=="dev" else PATHS
    jobs=[(args.split,i,g,c,args.design,paths) for i in range(N[args.split]) for g in (0,1) for c in (0,1)]
    with ProcessPoolExecutor(args.workers,initializer=boot) as ex:
        for _ in ex.map(one,jobs):
            pass


if __name__=="__main__":
    main()
