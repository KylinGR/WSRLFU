"""Take technical camera samples at disjoint seeds, emitting IDs and pose without using an inspection policy."""
import argparse,sys
from pathlib import Path
import quaternion,numpy as np
from inspect_scene import locations
from camera import Camera
def take(base,out):
 cam=Camera(*locations('hm3d:GLAQ4DNUx5U',base))
 xy=np.asarray([(u,v) for v in range(7,256,16) for u in range(7,256,16)])
 f=128/np.tan(np.deg2rad(40));local=np.column_stack(((xy[:,0]+.5-128)/f,-(xy[:,1]+.5-128)/f,-np.ones(len(xy))))
 orig=[];directions=[];inst=[];keys=[]
 for seed in (16798001,16798002):
  start=cam.initial(seed)
  for turn in range(8):
   cam.agent.set_state(start)
   for _ in range(turn):cam.agent.act('turn_right')
   state=cam.agent.get_state();_,mask=cam.observe(state);sensor=state.sensor_states['rgb'];direction=local@quaternion.as_rotation_matrix(sensor.rotation).T
   directions.extend(direction/np.linalg.norm(direction,axis=1)[:,None]);orig.extend([sensor.position.copy()]*len(xy));inst.extend(mask[xy[:,1],xy[:,0]].tolist())
 np.savez_compressed(out,origin=orig,direction=directions,mask=inst);cam.close()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('output',type=Path);a=p.parse_args();take(a.base,a.output)
