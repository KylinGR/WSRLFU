"""Execute the four figure episodes online through the frozen sighted policy."""
from itertools import product
import json
import numpy as np
from native import HERE,spec,checklock,AliasScene
from trace_test import LoggedScene
from optics import decode,preview


def main():
    checklock("acquisition_lock.json");checklock("test_lock.json")
    policy=json.loads((HERE/"fit.json").read_bytes())["policies"]["sighted"]
    sim=LoggedScene();result=[]
    for g,c in product((0,1),(0,1)):
        out=HERE/"live_first"/f"000_{g}_{c}";out.mkdir(exist_ok=True,parents=True)
        memory={}
        def choose(stage,f,clock):
            if stage=="front":
                return "side"
            if stage=="side":
                v=int(preview(f));path=policy["paths"].get(str(v),"s_pass");memory.update(side=v,path=path)
                return path[2:]
            obs=decode(f) if f is not None else -1
            return policy["answers"].get(f'{memory["side"]}/{memory["path"]}/{obs}',-1)
        row,track=sim.run_branch(spec("test",0,g,c,"fixed_optics"),choose,out)
        original=HERE/"test_fixed_optics"/out.name/memory["path"]
        old=json.loads((original/"episode.json").read_bytes())
        expected_group=json.loads((original/"prefix.json").read_bytes())
        observed_group=json.loads((out/"prefix.json").read_bytes())
        assert expected_group==observed_group and [r["raw_sha"] for r in row["receipts"]]==[r["raw_sha"] for r in old["receipts"]]
        with np.load(original/"motion.npz") as f:
            assert np.array_equal(track,f["track"]) and np.array_equal(np.asarray(sim.cart_log,np.float32),f["carriage"])
        np.savez_compressed(out/"motion.npz",track=track,carriage=np.asarray(sim.cart_log,np.float32))
        (out/"episode.json").write_text(json.dumps(row,separators=(",",":"))+"\n")
        assert row["continuation"]==old["continuation"] and row["declared"]==old["declared"] and row["time"]==old["time"]
        result.append(dict(shutter=g,cargo=c,path=memory["path"],declared=row["declared"],motion_equals_archived=True,
                          full_hashes=[r["raw_sha"] for r in row["receipts"]],elapsed=row["time"]-row["decision"]))
    sim.render.close()
    (HERE/"live_first.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
