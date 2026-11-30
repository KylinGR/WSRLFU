"""Additional diagnostic: rerun one forced-return trajectory per physical world and intersect RGB color votes with actual object masks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,hashlib,tempfile
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
from mission import HERE,OLD,Recorded,Order,config
from temporal_lock import verify
from atrium import mj
def init():
    global sim,reader,t
    verify();sim=Recorded();t=json.loads((OLD/'fit.json').read_text())['threshold'];reader=Order('always',0,t)
def crop(im):
    R,G,B=np.moveaxis(im.astype(float),2,0);h,w=R.shape
    mag=(R-G>35)&(B-G>25)&(R>60)&(B>45)
    mag[:int(.15*h)]=False;mag[int(.93*h):]=False
    lab,n=label(mag);parts=[]
    for i,sl in enumerate(find_objects(lab),1):
        if sl is not None and np.count_nonzero(lab[sl]==i)>=2:parts.append(sl)
    clip=np.zeros_like(mag)
    if len(parts)>=2:
        x=min(q[1].start for q in parts);X=max(q[1].stop for q in parts);y=min(q[0].start for q in parts);Y=max(q[0].stop for q in parts);span=X-x
        if span>=7:clip[max(0,int(y-.7*span)):min(h,int(Y+.30*span)+1),x:X]=True
    return [clip&(B-R>26)&(B-G>16)&(B>53),clip&(R-G>17)&(G-B>13)&(R>60)]
def worker(j):
    i,w=j
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);row,track=sim.mission(config(i,w),reader,tmp,predict=reader.read);out=[]
        for obs,(cam,pose,turned) in zip(row['reads'],sim._audit_poses):
            if not turned:continue
            a=np.asarray(Image.open(tmp/(obs['kind']+'.png')));m=sim.model;sim.d.qpos[:]=pose;mj.mj_forward(m,sim.d)
            sim.render.enable_segmentation_rendering();sim.render.update_scene(sim.d,camera=cam);mask=sim.render.render().copy();sim.render.disable_segmentation_rendering()
            color=crop(a);px=[];all_px=[]
            for bit,geom in enumerate(('blue_stencil','cargo_crate')):
                visible=(mask[:,:,0]==m.geom(geom).id)&(mask[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
                px.append(int(np.count_nonzero(visible & color[bit])));all_px.append(int(color[bit].sum()))
            out.append(dict(layout=i,world=w,kind=obs['kind'],sha=obs['sha'],feature=obs['feat'],sign=reader.read(obs['feat']),in_vote=px,votes=all_px,segmented=obs['audit_pixels_clear_occupied']))
        return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);a=p.parse_args();verify()
    with ProcessPoolExecutor(a.workers,initializer=init) as ex:
        rows=[r for group in ex.map(worker,[(i,w) for i in range(80) for w in range(4)]) for r in group]
    (HERE/'source_alignment.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
