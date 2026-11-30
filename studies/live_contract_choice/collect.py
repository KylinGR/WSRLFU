from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,argparse,sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=HERE.parent/"rgb_alias_patrol"
sys.path.insert(0,str(OLD))
from trace_test import LoggedScene
import native
from physical import scripted
from optics import preview,decode
from planner import CONTRACTS,ALL,key
class SamplingScene(LoggedScene):
    def mark(self,name,success=None):
        super().mark(name,success)
        if name.startswith("first_"):
            self.prefixes["common_root"]=dict(ticks=self.ticks,time=self.d.time,sha=self.motor_hash.hexdigest())
def check():
    lk=json.loads((HERE/"design_lock.json").read_bytes())
    for path,expected in lk["files"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
def boot():
    global sim,pol,reg
    sim=SamplingScene();pol=json.loads((HERE/"plans.json").read_bytes());reg=json.loads((HERE/"registry.json").read_bytes());native.BASE["new_contracts"]=reg["base"]
def online(plan,log):
    h={}
    def select(stage,f,clock):
        if stage in ("front","side"):
            acquired=any(r["kind"]==stage and r["turned"] for r in sim.receipts)
            symbol=int(preview(f)) if acquired else -1
            if stage=="front":
                h["f"]=symbol;h["s"]=-2
                a=plan["root"].get(str(symbol),"pass");h["tag"]=a
            else:
                h["s"]=symbol;h["tag"]=plan["next"].get(f'{h["f"]}/{symbol}',"s_pass");a=h["tag"][2:]
            log.append(dict(stage=stage,purchased=acquired,symbol=symbol,act=a,clock=clock))
            return a
        obs=decode(f) if f is not None else -1
        a=plan["answer"].get(key(h["f"],h["tag"],h["s"],obs),1 if plan["force"] else -1)
        log.append(dict(stage=stage,symbol=int(obs),act=a,clock=clock))
        return a
    return select
def job(world):
    i,g,c=world;cfg=native.spec("new_contracts",i,g,c,"fixed_optics")
    assert cfg["seed"]==reg["seeds"][i] and cfg["height"]==reg["height_by_layout"][i]
    for name in (*CONTRACTS,*ALL):
        dst=HERE/"raw"/f"{i:03}_{g}_{c}"/name;dst.mkdir(parents=True,exist_ok=True)
        if (dst/"episode.json").exists():continue
        log=[];controller=online(pol[name]["free"],log) if name in CONTRACTS else scripted(name)
        row,track=sim.run_branch(cfg,controller,dst);row.update(executor=name,call_log=log)
        for r,(_,pose,_) in zip(row["receipts"],sim._audit_poses):r["pose_sha"]=hashlib.sha256(pose.tobytes()).hexdigest()
        np.savez_compressed(dst/"motion.npz",track=track,carriage=np.asarray(sim.cart_log,np.float32))
        temp=dst/"episode.tmp";temp.write_text(json.dumps(row,separators=(",",":"))+"\n");temp.replace(dst/"episode.json")
    return True
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=28);args=parser.parse_args();check()
    with ProcessPoolExecutor(args.workers,initializer=boot) as ex:
        done=sum(ex.map(job,product(range(36),(0,1),(0,1))))
    assert done==144
    from datetime import datetime,timezone
    (HERE/"collected.json").write_text(json.dumps(dict(worlds=done,independent_integrations=1152,closed_loop=288,branch_recordings=864,completed_utc=datetime.now(timezone.utc).isoformat()),indent=2)+"\n")
