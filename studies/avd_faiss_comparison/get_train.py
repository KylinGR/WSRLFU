"""Obtain the fixed non-test-home FAISS training matrix from original Faster R-CNN source records."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'avd_learned_search'))
from optics import normalize
from prepare import catalog

def prepare(work,archive,index,repo):
    work.mkdir(parents=True,exist_ok=True)
    training={s for s,_,_,_ in catalog(repo,'training_set')}
    held={s for split in ('exploration_familiar_objects_unfamiliar_scenes','approaching_familiar_objects_unfamiliar_scenes') for s,_,_,_ in catalog(repo,split)}
    assert training.isdisjoint(held)
    paths=[]
    for key in index.read_text().splitlines():
        parts=key.split('/')
        if len(parts)==5 and parts[1] in training and parts[2:4]==['cropped_object_proposals_faster_rcnn_bottlenecks','0'] and key.endswith('.npy'):
            paths.append(key)
    chosen=sorted(paths,key=lambda k:(hashlib.sha256(k.encode()).digest(),k))[:12288]
    assert len(set(chosen))==12288
    names=work/'faiss-members.txt';names.write_text('\n'.join(chosen)+'\n')
    loc=work/'train-raw';loc.mkdir(exist_ok=True)
    if not all((loc/k).is_file() for k in chosen):
        subprocess.run(['tar','-xzf',str(archive.resolve()),'-C',str(loc),'-T',str(names.resolve()),'--no-same-owner','--no-same-permissions'],check=True)
    data=np.stack([normalize(np.load(loc/k,allow_pickle=False)) for k in chosen])
    assert data.shape==(12288,2048) and data.dtype==np.float32
    np.save(work/'train.npy',data,allow_pickle=False)
    print('training sample',len(chosen),'eligible source records',len(paths),'training homes',len(training),
          'matrix SHA256',hashlib.sha256(data.tobytes()).hexdigest(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('work','archive','index','repo'):ap.add_argument(k,type=Path)
    a=ap.parse_args();prepare(a.work,a.archive,a.index,a.repo)
