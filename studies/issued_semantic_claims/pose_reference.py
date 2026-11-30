"""Replay a bounded set of calibration perturbations against the recorded RGB-D annotations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from registry import HERE,guard
sys.path.insert(0,str(HERE.parent/'mobile_view_risk'))
from reference import for_frame,TURNS,CLASSES,iou

FRAMES=Path('/tmp/semantic-issued-frames')
FEATURES=Path('/tmp/semantic-issued-features')
POSES=(('nominal',0.,0.),('left05',-.05,0.),('right05',.05,0.),('rotate_minus2',0.,-2.),('rotate_plus2',0.,2.))
def compute(arg):
    visit,row=arg;vid=visit['video_id'];base=FRAMES/vid
    if all(row['missing']):return {key:dict(gold=[[-1]*3]*3,overlap=[[0]*3]*3) for key,_,_ in POSES}
    positions=np.loadtxt(base/'poses.txt');manifest=json.loads((base/'source.json').read_bytes())
    anno=json.loads((base/'annotation.json').read_bytes());out={}
    for key,dx,angle in POSES:
        p=positions.copy()
        if dx or angle:
            rel=Rotation.from_euler('y',angle,degrees=True)
            p[:,1:4]=(rel*Rotation.from_rotvec(p[:,1:4])).as_rotvec()
            p[:,4:7]=rel.apply(p[:,4:7])+[dx,0.,0.]
        g=[];o=[]
        for t,stamp in enumerate(manifest['times']):
            rec=for_frame(base,stamp,t,anno,p,TURNS[visit['sky_direction']])
            g.append([{'negative':0,'positive':1,'indeterminate':-1}[rec['gold'][c]] for c in CLASSES])
            o.append([int(max([iou(row['box'][t][j],b) for b in rec['boxes'][c]],default=0.)>=.5) for j,c in enumerate(CLASSES)])
        if key=='nominal':
            assert g==row['gold'] and o==(np.asarray(row['iou'])>=.5).astype(int).tolist()
        out[key]=dict(gold=g,overlap=o)
    return out
def run(part,workers):
    guard(part);visits=json.loads((HERE/'registry.json').read_bytes())[part]
    rows=[json.loads(s) for s in (HERE/(part+'_values.jsonl')).read_text().splitlines()]
    assert len(visits)==len(rows)
    with ProcessPoolExecutor(workers) as pool:
        refs=list(pool.map(compute,zip(visits,rows),chunksize=2))
    (HERE/(part+'_poses.jsonl')).write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in refs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('part');p.add_argument('--workers',type=int,default=16);a=p.parse_args();run(a.part,a.workers)
