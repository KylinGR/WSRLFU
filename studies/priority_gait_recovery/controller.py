"""A bounded waypoint recovery on top of the unchanged articulated Go2."""
import math
from pathlib import Path
import sys

import numpy as np

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/"priority_patrol"))
from scene import Tower


class RecoveryTower(Tower):
    def setup_tower(self,config,origin):
        super().setup_tower(config,origin)
        self.recovery_events=[]

    def walk(self,target_x):
        start=float(self.d.time)
        budget=5+3.2*abs(target_x-self.d.qpos[0])
        anchor_t=start
        anchor_error=abs(target_x-self.d.qpos[0])
        recovered=False
        event=None
        while not self.fail and self.d.time<start+budget:
            dx=target_x-self.d.qpos[0]
            distance=abs(dx)
            if distance<.055 and abs(self.d.qpos[1])<.38:
                if event is not None:event["waypoint_reached_s"]=float(self.d.time)
                return True
            if not recovered:
                if self.d.time-anchor_t>=1.0:
                    if distance>.40 and anchor_error-distance<.035:
                        recovered=True
                        trigger=float(self.d.time)
                        budget+=7.
                        event=dict(time=trigger,target=float(target_x),deck=int(self.deck),
                                   x=float(self.d.qpos[0]),y=float(self.d.qpos[1]),yaw=float(self.yaw()),
                                   prior_signed_progress_m=float(anchor_error-distance),waypoint_reached_s=None)
                        self.recovery_events.append(event)
                        while not self.fail and self.d.time<trigger+.30:self.step([0.,0.,0.])
                        continue
                    anchor_t=float(self.d.time);anchor_error=distance
                self.step(self.locomotion(target_x))
                continue
            desired=0. if dx>=0 else math.pi
            e=math.atan2(math.sin(desired-self.yaw()),math.cos(desired-self.yaw()))
            if abs(e)>.40 and self.d.time<event["time"]+5.80:
                self.step([0.,0.,math.copysign(1.2,e)])
            else:
                vx,vy,_=self.locomotion(target_x)
                self.step([vx,vy,float(np.clip(1.4*e,-1.2,1.2))])
        if not self.reason:self.reason="walk_timeout"
        return False
