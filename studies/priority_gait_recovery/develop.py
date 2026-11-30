import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from controller import P,RecoveryTower
import sys


def worker(i):
    inp=P.parent/"priority_patrol"/"dev_raw"/f"layout_{i:03d}.json"
    original=json.loads(inp.read_text())
    src=original["config"]
    tower=RecoveryTower(src["height"])
    output=[]
    for direction in ("up","down"):
        for branch in ("early","pass","return"):
            tag=direction+"_"+branch
            old=original["rows"][tag]
            new,tr=tower.patrol(src,direction,branch)
            output.append(dict(layout=i,tag=tag,old=old["service"],new=new["service"],
                    original_seconds=old["seconds"],seconds=new["seconds"],reason=new["reason"],recovery=tower.recovery_events))
    return output


if __name__=="__main__":
    cases=list(map(int,sys.argv[1:])) or list(range(6))
    with ProcessPoolExecutor(max_workers=6) as pool:out=[rr for group in pool.map(worker,cases) for rr in group]
    (P/"development.json").write_text(json.dumps(out,indent=2)+"\n")
    for r in out:
        if r["recovery"] or not r["old"] or not r["new"]:
            print(r["layout"],r["tag"],r["old"],r["new"],round(r["original_seconds"],2),round(r["seconds"],2),[(round(e["time"],1), e["waypoint_reached_s"]) for e in r["recovery"]],r["reason"])
