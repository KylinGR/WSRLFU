"""Use the unchanged official-source and RGB processing code on new study files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
LEARNED=HERE.parent/'learned_view_evidence'
os.environ['LEARNED_VIEW_FRAMES']='/tmp/semantic-reachable-rgb-frames'
os.environ['LEARNED_VIEW_ARCHIVES']='/tmp/semantic-reachable-rgb-archives'
os.environ['LEARNED_VIEW_FEATURES']='/tmp/semantic-reachable-rgb-features'
sys.path.insert(0,str(LEARNED))
import acquire
from register_new import verify


def guard(part):
    verify()
    if part=='test':
        c=HERE/'calibration_packet.json'
        assert hashlib.sha256(c.read_bytes()).hexdigest()==(HERE/'calibration.sha256').read_text().strip()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('acquire','views','values'))
    parser.add_argument('part',choices=('calibration','test'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--workers',type=int,default=24)
    a=parser.parse_args()
    guard(a.part)
    acquire.HERE=HERE;acquire.guard=guard
    if a.stage=='acquire':
        sys.argv=[sys.argv[0],a.part,'--workers',str(a.workers)];acquire.main()
    elif a.stage=='views':
        import views
        views.HERE=HERE;views.guard=guard;views.run(a)
    else:
        import model
        model.HERE=HERE;model.guard=guard;model.output(a.part)
