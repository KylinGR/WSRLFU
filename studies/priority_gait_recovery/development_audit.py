"""Verify original motor trace prefixes and capture the mechanics of every triggered development branch."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from controller import P,RecoveryTower


def one(i):
    base=P.parent/"priority_patrol"/"dev_raw"/f"layout_{i:03d}"
    setup=json.loads(base.with_suffix(".json").read_text())
    native=np.load(base.with_suffix(".npz"))
    tower=RecoveryTower(setup["config"]["height"])
    match=0;full=0;items=[];arrays={}
    for direction in ("up","down"):
        for branch in ("early","pass","return"):
            k=f"{direction}_{branch}"
            old=native[k]
            row,now=tower.patrol(setup["config"],direction,branch)
            trig=tower.recovery_events
            if not trig:
                assert np.array_equal(now,old), (i,k)
                full+=1
                continue
            assert len(trig)==1
            t=trig[0]["time"]
            prefix=old[old[:,0]<t-.03]
            assert np.array_equal(now[:len(prefix)],prefix), (i,k)
            match+=len(prefix)
            # Motion excerpt coordinates, orientation and load-bearing feet are measured native states.
            for name,x in (('original',old),('recovery',now)):
                view=x[(x[:,0]>t-1.1)&(x[:,0]<t+13)]
                arrays[f"{i}_{k}_{name}"]=view[:,[0,1,2,5,9,10,15,19,20,21]]
            end=min(t+5.8,float(now[-1,0]))
            after=now[np.argmin(abs(now[:,0]-end))]
            items.append(dict(layout=i,branch=k,prefix_samples=len(prefix),baseline_success=setup["rows"][k]["service"],
                              recovery_success=row["service"],trigger_time=t,yaw_when_triggered=trig[0]["yaw"],
                              yaw_by_end_of_turn=float(after[5]),x_by_end_of_turn=float(after[1]),
                              x_original_same_time=float(old[np.argmin(abs(old[:,0]-end)),1])))
    return items,match,full,arrays


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:groups=list(pool.map(one,range(6)))
    out=dict(unchanged_entire_branches=sum(g[2] for g in groups),
             identical_pretrigger_motor_samples=sum(g[1] for g in groups),triggered=[s for g in groups for s in g[0]],
             excerpt_columns=["t","x","y","yaw","vx","vy","car_z","upper_gate","support_feet","load_N"])
    (P/"development_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez_compressed(P/"triggered_development_traces.npz",**{k:a for g in groups for k,a in g[3].items()})
    print(out["unchanged_entire_branches"],out["identical_pretrigger_motor_samples"],len(out["triggered"]))
