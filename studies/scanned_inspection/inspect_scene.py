"""Collect a fixed, geometry-seeded finite action tree; source masks only go to the evaluator."""
import argparse
from hashlib import sha256
import itertools
import json
from multiprocessing.connection import Client
from pathlib import Path
from camera import Camera,ACTIONS
from receipts import receipt

def locations(scene,base):
    if scene.startswith('hm3d'):
        sub=scene.split(':',1)[1]; directory=next(base.glob('*-'+sub))
        config=base/('hm3d_annotated_example_basis.scene_dataset_config.json' if sub=='GLAQ4DNUx5U' else 'hm3d_example_basis.scene_dataset_config.json')
        return directory/(sub+'.basis.glb'),config,directory/(sub+'.basis.navmesh')
    directory=base/scene/'habitat'
    return directory/'replica_stage.stage_config.json',base/'replica.scene_dataset_config.json',directory/'mesh_semantic.navmesh'

def get_tree(sim,seed,conn):
    queue={'':(sim.initial(seed),0.,0)};full={}
    for level in range(4):
        names=sorted(queue)
        for offset in range(0,len(names),8):
            batch=names[offset:offset+8];frames=[sim.observe(queue[tag][0]) for tag in batch]
            conn.send([im for im,_ in frames]);obs=conn.recv()
            for tag,(im,seg),p in zip(batch,frames,obs):
                s,dist,blocked=queue[tag]
                full[tag]=receipt(im,seg,sim.categories,p,s,dist,blocked)
        if level<3:
            queue={tag+a:sim.follow(val[0],a) for tag,val in queue.items() for a in ACTIONS}
    assert len(full)==40
    return full

def run(a):
    files=locations(a.scene,a.base);annotated=a.scene not in ('hm3d:CFVBbU9Rsyb','hm3d:NBg5UqG3di3');sim=Camera(*files,semantics=annotated)
    conn=Client(str(a.socket),family='AF_UNIX')
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in range(a.seed,a.seed+a.count):
        path=a.out/(str(seed)+'.json')
        if path.exists():continue
        data=get_tree(sim,seed,conn)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'scene':a.scene,'seed':seed,'paths':data},separators=(',',':'))+'\n')
        tmp.replace(path);print(seed,len(data),flush=True)
    conn.send(None);conn.close();sim.close()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('base',type=Path);p.add_argument('socket',type=Path);p.add_argument('out',type=Path);p.add_argument('seed',type=int);p.add_argument('count',type=int);run(p.parse_args())
