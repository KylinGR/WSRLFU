"""Matched outbound and return gait trials on a passage with a raised landing."""
from pathlib import Path
import math
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
V=HERE/'vendor'
sys.path.insert(0,str(V))
import go2_runtime as rt

FEET=('FL','FR','RL','RR')
# Column order for stored traces; odometry is relative to the assigned start.
COLUMNS=('time','progress','lateral','height_over_floor','upright','forward_velocity',
         'lateral_velocity','angular_speed','joint_effort_rms','foot_FL','foot_FR','foot_RL','foot_RR','trunk_contact')


def config(i,development=False):
    r=np.random.default_rng((9307011 if development else 9711001)+i)
    return dict(id=i,mu=float(r.uniform(.08,.92)),rise=float(r.uniform(.00,.105)),
                load=float(r.choice([2.,4.,6.])),jitter=float(r.uniform(-.025,.025)),
                yaw=float(r.uniform(-.04,.04)),side=int(r.choice([-1,1])))


class Passage:
    def __init__(self):
        root=ET.parse(V/'unitree_go2/go2.xml').getroot()
        root.find('compiler').set('meshdir',str(V/'unitree_go2/assets'))
        body=root.find('worldbody');ground=dict(type='box',size='3 1 .12',priority='3',condim='3',friction='.6 .005 .0001')
        ET.SubElement(body,'geom',name='left',pos='-3 0 -.12',rgba='.5 .5 .51 1',**ground)
        ET.SubElement(body,'geom',name='right',pos='3 0 -.12',rgba='.32 .38 .40 1',**ground)
        model=self.model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.base=model.body('base').id
        self.mass0=float(model.body_mass[self.base])
        self.floor=np.array([model.geom(k).id for k in ('left','right')])
        self.foot_ids=[model.geom(k).id for k in FEET]
        self.trunk=set(np.flatnonzero(model.geom_bodyid==self.base))
        self.d=mj.MjData(model)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.policy=rt.Go2Policy.__new__(rt.Go2Policy)
        self.policy.sess=ort.InferenceSession(str(V/'go2_policy.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        assert [model.joint(i).name for i in range(1,13)]==list(rt.ROBOT_ORDER)
        self.default=rt.DEFAULT_ISAAC[rt.ISAAC_TO_ROBOT]
        self.decim=int(round(.02/model.opt.timestep))
        assert abs(self.decim*model.opt.timestep-.02)<1e-8
        self.heading=np.empty(9);self.velocity=np.empty(6)

    def walk(self,c,reverse=False,loaded=False,frames=False):
        m,d=self.model,self.d
        direction=c['side']*(-1 if reverse else 1)
        start=-direction*.85; heading=(math.pi if direction==-1 else 0.)+c['yaw']
        m.body_mass[self.base]=self.mass0+(c['load'] if loaded else 0.)
        # Both surfaces override the foot friction. The left landing has a dry
        # known finish. The raised right landing can have low friction.
        m.geom_friction[self.floor,0]=[.9,c['mu']]
        m.geom_pos[self.floor[1],2]=-.12+c['rise']
        mj.mj_setConst(m,d);mj.mj_resetData(m,d)
        d.qpos[:7]=[start,c['jitter'],.42+(c['rise'] if start>0 else 0.),math.cos(heading/2),0.,0.,math.sin(heading/2)]
        d.qpos[7:]=self.default;mj.mj_forward(m,d)
        self.policy.prev_action=np.zeros(12,np.float32)
        obs=[];photos=[];ren=None
        if frames:
            ren=mj.Renderer(m,height=300,width=520)
            cam=mj.MjvCamera();cam.lookat[:]=[0,0,.18];cam.distance=2.4;cam.azimuth=92;cam.elevation=-16
        tau=np.zeros(12);failed=False;reached=False
        try:
            for k in range(int(7./m.opt.timestep)+1):
                if k%self.decim==0:
                    mj.mju_quat2Mat(self.heading,d.qpos[3:7]);rotation=self.heading.reshape(3,3)
                    yaw=math.atan2(rotation[1,0],rotation[0,0])
                    intended=(0 if direction==1 else math.pi)
                    err=math.atan2(math.sin(intended-yaw),math.cos(intended-yaw))
                    command=np.array([.70,np.clip(-.7*direction*d.qpos[1],-.24,.24),np.clip(1.3*err,-.7,.7)])
                    mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,self.base,self.velocity,0)
                    target=self.policy.step(quat=d.qpos[3:7],ang_vel_world=self.velocity[:3],lin_vel_world=self.velocity[3:],
                        joint_pos_robot=d.qpos[7:],joint_vel_robot=d.qvel[6:],command=command)
                    if k%(5*self.decim)==0:
                        contacts=set()
                        for ct in d.contact:
                            g1,g2=ct.geom
                            if g1 in self.floor:contacts.add(g2)
                            elif g2 in self.floor:contacts.add(g1)
                        progress=direction*(d.qpos[0]-start)
                        height=d.qpos[2]-(c['rise'] if d.qpos[0]>0 else 0.)
                        flags=[int(g in contacts) for g in self.foot_ids]
                        row=[d.time,progress,d.qpos[1],height,rotation[2,2],direction*self.velocity[3],self.velocity[4],
                             np.linalg.norm(self.velocity[:3]),np.linalg.norm(tau)/np.sqrt(12),*flags,int(bool(self.trunk & contacts))]
                        obs.append(row)
                        if ren and (len(obs) in (4,12,22,32,42) or progress>=1.68):
                            ren.update_scene(d,cam);photos.append(ren.render().copy())
                        if d.time>.30 and (height<.15 or rotation[2,2]<.55 or abs(d.qpos[1])>.50):
                            failed=True;break
                        if progress>=1.7:
                            reached=True;break
                qv=d.qvel[6:]
                desired=rt.KP*(target-d.qpos[7:])-rt.KV*qv
                upper=np.clip(33.5*(1-qv/21),0,33.5);lower=np.clip(-33.5*(1+qv/21),-33.5,0)
                tau=np.clip(desired,lower,upper);d.ctrl[:]=tau
                mj.mj_step(m,d)
        finally:
            if ren:ren.close()
        trace=np.array(obs,dtype=np.float32)
        success=bool(reached and not failed and np.all(trace[:,9:13].sum(axis=0)>=2))
        return trace,success,photos
