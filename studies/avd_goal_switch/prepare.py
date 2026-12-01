"""Create a local label-blind discovery actor tree before running the switched policy."""
import argparse
import json
from pathlib import Path

EDGES=("forward","backward","left","right","rotate_ccw","rotate_cw")
def prepare(data,out):
    for room in ("Home_010_1","Home_015_1"):
        target=out/room;target.mkdir(parents=True,exist_ok=True)
        rows=json.loads((data/room/"annotations_new.json").read_bytes())
        fields=set(EDGES)|{"faster_rcnn_proposals"}
        safe={name:{k:v for k,v in row.items() if k in fields} for name,row in rows.items()}
        (target/"annotations_new.json").write_text(json.dumps(safe,separators=(",",":"),sort_keys=True)+"\n")
        for kind in ("bottleneck","cropped_object_proposals_faster_rcnn_bottlenecks"):
            p=target/kind
            if not p.exists():p.symlink_to((data/room/kind).resolve(),target_is_directory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();prepare(a.data,a.out)
