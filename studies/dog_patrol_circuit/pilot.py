"""Development-only free-base turn and waypoints for a continuous return."""
import math
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dog_passage'))
from simulator import Passage,mj,rt

class Circuit(Passage):
    def reset(self,mu,rise,side=1,load=0.):
        m,d=self.model,self.d;self.rise=rise
        m.geom_friction[self.floor,0]=[.9,mu];m.geom_pos[self.floor[1],2]=-.12+rise
        m.body_mass[self.base]=self.mass0+load
        mj.mj_setConst(m,d);mj.mj_resetData(m,d)
        q=[0,0,0,1] if side<0 else [1,0,0,0]
        d.qpos[:7]=[-side*.85,0.,.42+(rise if side<0 else 0.),*q];d.qpos[7:]=self.default
        mj.mj_forward(m,d);self.policy.prev_action=np.zeros(12,np.float32)
        self.tau=np.zeros(12);self.k=0;self.track=[];self.fail=False
    def step(self,cmd):
        m,d=self.model,self.d
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,self.base,self.velocity,0)
        target=self.policy.step(quat=d.qpos[3:7],ang_vel_world=self.velocity[:3],lin_vel_world=self.velocity[3:],
                          joint_pos_robot=d.qpos[7:],joint_vel_robot=d.qvel[6:],command=np.asarray(cmd))
        if self.k%5==0:
            mj.mju_quat2Mat(self.heading,d.qpos[3:7]);rot=self.heading.reshape(3,3)
            row=[d.time,*d.qpos[:3],rot[2,2],math.atan2(rot[1,0],rot[0,0]),*self.velocity]
            self.track.append(row);self.fail=d.time>.3 and (row[3]-(self.rise if row[1]>0 else 0)<.15 or row[4]<.55 or abs(row[2])>1.)
        if self.fail:return
        for _ in range(self.decim):
            qv=d.qvel[6:];tau=rt.KP*(target-d.qpos[7:])-rt.KV*qv
            upper=np.clip(33.5*(1-qv/21),0,33.5);lower=np.clip(-33.5*(1+qv/21),-33.5,0)
            self.tau=np.clip(tau,lower,upper);d.ctrl[:]=self.tau;mj.mj_step(m,d)
        self.k+=1
    def leg(self,target_x,sign,deadline=8.):
        d=self.d;t0=d.time
        while d.time<t0+deadline and not self.fail:
            if sign*(d.qpos[0]-target_x)>=0:return True
            mj.mju_quat2Mat(self.heading,d.qpos[3:7]);rot=self.heading.reshape(3,3)
            yaw=math.atan2(rot[1,0],rot[0,0])
            err=math.atan2(math.sin((0 if sign==1 else math.pi)-yaw),math.cos((0 if sign==1 else math.pi)-yaw))
            self.step([.7,np.clip(-.7*sign*d.qpos[1],-.24,.24),np.clip(1.3*err,-.7,.7)])
        return False
    def turn(self,sign):
        d=self.d;t0=d.time;ang=math.pi if sign<0 else 0.
        while d.time<t0+9. and not self.fail:
            mj.mju_quat2Mat(self.heading,d.qpos[3:7]);R=self.heading.reshape(3,3)
            yaw=math.atan2(R[1,0],R[0,0]);err=math.atan2(math.sin(ang-yaw),math.cos(ang-yaw))
            if abs(err)<.22:return True
            self.step([0,0,np.clip(1.65*err,-1.2,1.2)])
        return False
def main():
    sim=Circuit()
    for mu,rise in ((.9,0),(.65,.035),(.35,.07),(.2,.1)):
        for ss in (-1,1):
            sim.reset(mu,rise,ss);a=sim.leg(ss*.85,ss)
            b=a and sim.turn(-ss);c=b and sim.leg(-ss*.85,-ss)
            print(mu,rise,ss,a,b,c,np.round(sim.d.qpos[:3],2),round(sim.d.time,2),flush=True)
if __name__=='__main__':main()
