"""Capture simulator camera rays on predetermined development poses, independent of inference."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from camera import Camera
from inspect_scene import locations
def main(args):
    paths=locations(args.scene,args.base);s=Camera(*paths,semantics=not args.scene.startswith('hm3d:'))
    import habitat_sim,magnum as mn
    dep=habitat_sim.CameraSensorSpec();dep.uuid='check_depth';dep.sensor_type=habitat_sim.SensorType.DEPTH;dep.resolution=[256,256];dep.position=mn.Vector3(0,1.05,0);dep.hfov=mn.Deg(80);s.sim.add_sensor(dep,0)
    xy=np.asarray([(x,y) for y in range(7,256,16) for x in range(7,256,16)])
    origins=[];dirs=[];mask=[];color=[];depth=[]
    parent=Path(args.out);parent.parent.mkdir(parents=True,exist_ok=True)
    for seed in ([16801001,16801002] if not args.scene.startswith('hm3d:') else [17001,17002]):
        st=s.initial(seed)
        for k in range(8):
            s.agent.set_state(st)
            for _ in range(k):s.agent.act('turn_right')
            cur=s.agent.get_state();rgb,seg=s.observe(cur)
            camera=cur.sensor_states['rgb']
            rot=camera.rotation
            import quaternion
            rotm=quaternion.as_rotation_matrix(rot)
            f=128/np.tan(np.deg2rad(40))
            local=np.array([[(x+.5-128)/f,-(y+.5-128)/f,-1.] for x,y in xy])
            unit=(rotm @ local.T).T;unit/=np.linalg.norm(unit,axis=1)[:,None]
            origins.extend(np.repeat(np.asarray(camera.position)[None,:],len(xy),axis=0))
            dirs.extend(unit)
            d=s.sim.get_sensor_observations()['check_depth'];depth.extend(d[xy[:,1],xy[:,0]])
            color.extend(rgb[xy[:,1],xy[:,0]])
            if seg is not None:mask.extend(seg[xy[:,1],xy[:,0]])
    s.close();np.savez_compressed(parent,origin=origins,direction=dirs,mask=mask,rgb=color,depth=depth)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('base',type=Path);p.add_argument('out');main(p.parse_args())
