"""Create an actor-only source tree with no ground-truth boxes or target visibility fields."""
import argparse
import json
from pathlib import Path

from prepare import SCANS

KEYS={'forward','backward','left','right','rotate_cw','rotate_ccw','faster_rcnn_proposals'}


def make(data,out):
    out.mkdir(parents=True,exist_ok=True)
    for room in SCANS:
        orig=data/room;target=out/room;target.mkdir()
        rows=json.loads((orig/'annotations_new.json').read_bytes())
        safe={n:{k:v for k,v in r.items() if k in KEYS} for n,r in rows.items()}
        assert all(len(KEYS-{'faster_rcnn_proposals'}-r.keys())==0 for r in safe.values())
        (target/'annotations_new.json').write_text(json.dumps(safe,separators=(',',':'),sort_keys=True)+'\n')
        for key in ('bottleneck','cropped_object_proposals_faster_rcnn_bottlenecks'):
            (target/key).symlink_to((orig/key).resolve(),target_is_directory=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();make(a.data,a.out)
