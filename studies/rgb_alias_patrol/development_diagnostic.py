"""Measure renderer optical clip settings and first surface at anomalous dev pixels."""
from native import AliasScene,spec,scripted,mj,HERE
from pathlib import Path
import numpy as np
sim=AliasScene()
for shutter in (0,1):
 c=spec('dev',0,shutter,0,'balcony'); r,t=sim.run_branch(c,scripted('s_wait'),HERE/'dev_diagnostic'/str(shutter))
 cam,q,ok=sim._audit_poses[1]
 sim.d.qpos[:]=q;mj.mj_forward(sim.model,sim.d);sim.render.update_scene(sim.d,camera=cam)
 a=sim.render.render().copy()
 print(shutter,'extent',sim.model.stat.extent,'center',sim.model.stat.center,'val',a[47,243],flush=True)
 sim.render.enable_segmentation_rendering();sim.render.update_scene(sim.d,camera=cam);ids=sim.render.render().copy()
 from collections import Counter
 print(shutter,'id',ids[47,243],sim.model.geom(int(ids[47,243,0])).name,flush=True)
 sim.render.disable_segmentation_rendering()
