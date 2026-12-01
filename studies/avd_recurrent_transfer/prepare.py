"""Extract exactly the native features required by the two published transfer suites."""
import argparse
import hashlib
from pathlib import Path
import subprocess

SCANS=('Home_001_2','Home_003_2','Home_005_2')
SOURCE='326590f5da31a0bd35c86630cb86607ae2a56672ab1076612f605c7ec063404c'


def prepare(archive,work):
    with archive.open('rb') as src:
        sha=hashlib.sha256()
        for buf in iter(lambda:src.read(8<<20),b''):sha.update(buf)
    if sha.hexdigest()!=SOURCE:raise ValueError('Unexpected version of source archive')
    work.mkdir(exist_ok=True,parents=True)
    wanted=[f'ActiveVisionDataset/{r}/{member}' for r in SCANS for member in ('annotations_new.json','image_structs.mat','bottleneck/*.npy','cropped_object_proposals_faster_rcnn_bottlenecks/0/*.npy')]
    subprocess.run(['tar','-xzf',archive,'-C',work,'--wildcards',*wanted],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('work',type=Path)
    a=p.parse_args();prepare(a.archive,a.work)
