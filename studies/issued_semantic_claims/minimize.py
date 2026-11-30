"""Produce only frame grades, evidence signs and binary overlap tests with per-split ordinal keys."""
import argparse,json
from pathlib import Path

def minimize(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    registry=json.loads((src/"registry.json").read_text())
    for part in ("calibration","test"):
        ids=registry[part]
        with (src/(part+"_values.jsonl")).open() as source,(dst/(part+"_values.jsonl")).open("x") as out:
            for i,(line,key) in enumerate(zip(source,ids,strict=True)):
                r=json.loads(line)
                assert r["visit_id"]==key["visit_id"]
                public=dict(visit_id=f"{part}-{i:03}",missing=r["missing"],gold=r["gold"],
                            iou=[[int(x>=.5) for x in f] for f in r["iou"]],channels={"context":r["channels"]["context"]})
                out.write(json.dumps(public,separators=(",",":"))+"\n")
        with (src/(part+"_poses.jsonl")).open() as source,(dst/(part+"_poses.jsonl")).open("x") as out:
            for line,_ in zip(source,ids,strict=True):
                r=json.loads(line)
                assert set(r)=={"nominal","left05","right05","rotate_minus2","rotate_plus2"}
                assert all(set(a)=={"gold","overlap"} for a in r.values())
                assert all(v in (-1,0,1) for a in r.values() for row in a["gold"] for v in row)
                assert all(v in (0,1) for a in r.values() for row in a["overlap"] for v in row)
                out.write(json.dumps(r,separators=(",",":"))+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args();minimize(a.source,a.destination)
