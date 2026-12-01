"""Reintegrate every normal-light dispatch with a current-state-first stopping rule."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,hashlib,os,sys
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'go2_rgb_shift'))
import run as apparatus
import importlib.util
spec=importlib.util.spec_from_file_location('original_shift_score',here.parent/'go2_rgb_shift'/'analyze.py')
score_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(score_module)
status=score_module.status

def batch(arg):
    idx,out=arg
    scene=apparatus.Scene('normal')
    try:
        for w in range(4):
            for target in range(2):
                folder=out/f'{idx:03d}'/f'w{w}'/f't{target}'
                folder.mkdir(parents=True,exist_ok=True)
                c=apparatus.config(idx,w,True)
                plan=apparatus.Order('resolve_current',target,json.loads((apparatus.OLD/'fit.json').read_bytes())['threshold'])
                row,track=scene.mission(c,plan,folder,predict=plan.read)
                row['current_stability_20ms']=[scene.lo,scene.hi,scene.n]
                row.update(mode='normal',target=target,config=c)
                for read,(cam,pose,turned) in zip(row['reads'],scene._audit_poses):
                    read['source_votes']=[0,0]
                    if not turned:continue
                    rgb=np.asarray(Image.open(folder/(read['kind']+'.png')))
                    assert hashlib.sha256(rgb.tobytes()).hexdigest()==read['sha']
                    votes=apparatus.crop(rgb);m=scene.model;scene.d.qpos[:]=pose
                    apparatus.mj.mj_forward(m,scene.d);scene.render.enable_segmentation_rendering()
                    scene.render.update_scene(scene.d,camera=cam);seg=scene.render.render().copy();scene.render.disable_segmentation_rendering()
                    for j,name in enumerate(('blue_stencil','cargo_crate')):
                        mask=(seg[:,:,0]==m.geom(name).id)&(seg[:,:,1]==int(apparatus.mj.mjtObj.mjOBJ_GEOM))
                        assert int(mask.sum())==read['audit_pixels_clear_occupied'][j]
                        read['source_votes'][j]=int((mask&votes[j]).sum())
                signs=[plan.read(v['feat']) for v in row['reads']]
                here_now=signs[1] if len(signs)>1 else -1
                if len(signs)>2:here_now=apparatus.merge(here_now,signs[2])
                row['final_memory']=[signs[0] if signs else -1,here_now]
                row['verified_outcome']=status(row,'source_votes')
                dest=folder/'mission.json';dest.write_text(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n')
    finally:scene.render.close()
    return idx
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(a.workers) as e:
        for i in e.map(batch,[(n,a.out) for n in range(24)]):print(i,flush=True)
