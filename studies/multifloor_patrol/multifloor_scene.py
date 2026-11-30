"""A continuous Go2 patrol in a two-storey building with a contact-bearing elevator."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pan_viewpoint"))
from pan_scene import Pan, mj, rt

A_X, B_X = -1.08, 3.02
LOW_DOOR, UP_DOOR, CENTER = 0., 1.94, .97
END = {"home": A_X-.22, "up": B_X+.22}
HEIGHT = (2.4, 2.7, 3.)
HOME = {"A": (A_X, 0), "B": (B_X, 1)}
TAGS = ("N","A","AB","B","BA")
TRACE = ("time","x","y","z","body_up","body_yaw","wx","wy","wz","vx","vy","vz",
         "pan","pan_speed","pan_torque","lift_z","lift_speed","door_low_open","door_high_open",
         "feet_on_platform","normal_load_N","hoist_force_N")

def layout(split, i):
    first = {"dev":1239100001,"fit":1239200001,"test":1239300001}[split]
    rng = np.random.default_rng(first+i)
    return dict(i=i,split=split,seed=first+i,world=int(rng.integers(16)),
                mu=float(rng.uniform(.72,.92)),offset=float(rng.uniform(-.02,.02)),
                yaw=float(rng.uniform(-.025,.025)),height=HEIGHT[i%3],geometry_bin=i%3)

def as_text(v):
    return ' '.join(str(float(z)) for z in v)

def build(base_xml):
    root=ET.fromstring(base_xml); world=root.find('worldbody'); drives=root.find('actuator')
    for old in list(world.findall("geom")): world.remove(old)
    for k in root.findall('./keyframe/key'):
        k.set('qpos',k.get('qpos')+' 0 0 0');k.set('ctrl',k.get('ctrl')+' 0 0 0')
    def box(parent,name,pos,half,color,mass=None):
        attrs=dict(name=name,type='box',pos=as_text(pos),size=as_text(half),rgba=color,condim='3',
                   priority='3',friction='.84 .005 .0001')
        if mass is not None:attrs['mass']=str(mass)
        return ET.SubElement(parent,'geom',attrs)
    # Each edge is physically separated from the platform by a 4 mm sill.
    box(world,'floor_A',(-1.8,0,-.12),(1.8,1.12,.12),'.45 .5 .48 1')
    box(world,'floor_B',(3.74,0,HEIGHT[0]-.12),(1.8,1.12,.12),'.45 .5 .48 1')
    for side,(x,h,sign) in enumerate(((A_X,0.,1),(B_X,HEIGHT[0],-1))):
        for j,dx in enumerate((-.66,.66)):
            box(world,f'wall_{side}_{j}',(x+dx,sign*1.0,h+.65),(.29,.09,.65),'.48 .5 .50 1')
        box(world,f'back_{side}',(x,sign*2.0,h+.70),(.70,.10,.70),'.2 .6 .2 1')
        for j in range(2):
            box(world,f'panel_{2*side+j}',(x,sign*1.55,h+(.32,.58)[j]),(.55,.07,.045),'.8 .2 .2 1')
    # Two lateral landing gates and one vertically driven slab. Forces on the
    # car act on its slide joint only; the robot has a free base and no weld.
    for label,x,h in (('car',CENTER,0.),('gate_A',LOW_DOOR-.08,0.),('gate_B',UP_DOOR+.08,HEIGHT[0])):
        body=ET.SubElement(world,'body',name=label,pos=as_text((x,0,h)),gravcomp='1')
        car = label=='car'
        ET.SubElement(body,'joint',name=label+'_slide',type='slide',axis='0 0 1' if car else '0 1 0',
                      limited='true',range='-.04 3.08' if car else '-.035 2.35',damping='16' if car else '4')
        if car:box(body,'platform',(0,0,-.10),(.966,1.10,.10),'.34 .47 .53 1',72)
        else:box(body,label+'_slab',(0,0,.59),(.035,1.03,.57),'.32 .45 .55 1',15)
        ET.SubElement(drives,'position',name=label+'_motor',joint=label+'_slide',
                      kp='44000' if car else '11500',kv='2900' if car else '350',
                      forcelimited='true',forcerange='-5000 5000' if car else '-1400 1400')
    return ET.tostring(root,encoding='unicode')

class Building(Pan):
    def __init__(self):
        super().__init__('pan')
        self.xml=build(self.xml)
        m=self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(m)
        self.base=m.body('base').id;self.head=m.body('inspection_head').id
        self.foot_ids={m.geom(name).id for name in ('FL','FR','RL','RR')}
        self.platform=m.geom('platform').id
        self.slides=[int(m.joint(n+'_slide').qposadr.item()) for n in ('car','gate_A','gate_B')]
        self.speeds=[int(m.joint(n+'_slide').dofadr.item()) for n in ('car','gate_A','gate_B')]
        self.motors=[m.actuator(n+'_motor').id for n in ('car','gate_A','gate_B')]
        assert (m.nq,m.nv,m.nu)==(23,22,16) and self.motors==[13,14,15]
        assert [m.joint(i).name for i in range(1,13)]==list(rt.ROBOT_ORDER)
        assert self.slides == [20,21,22]
        self.elevations=np.arange(-25,11)
        el=np.deg2rad(self.elevations)
        self.directions=np.column_stack((np.cos(el),np.zeros(len(el)),np.sin(el)))
        self.up_geoms=['floor_B','wall_1_0','wall_1_1','back_1']
        self.original_z={n:float(m.geom(n).pos[2]) for n in self.up_geoms}

    def setup(self,c):
        self.config=c;h=self.h=c['height'];m,d=self.model,self.d
        for n,z in self.original_z.items():m.geom(n).pos[2]=z+h-HEIGHT[0]
        m.body('gate_B').pos[2]=h
        for b in range(4):
            m.geom(f'panel_{b}').pos[2]=((h if b>=2 else 0)+(.32,.58)[b%2]) if c['world']&(1<<b) else -1.0
        for n in ('floor_A','floor_B','platform'):m.geom(n).friction[0]=c['mu']
        mj.mj_setConst(m,d);mj.mj_resetData(m,d)
        d.qpos[:7]=[A_X,c['offset'],.42,np.cos(c['yaw']/2),0,0,np.sin(c['yaw']/2)]
        d.qpos[7:19]=self.default;d.qpos[19:]=0.
        mj.mj_forward(m,d)
        self.policy.prev_action=np.zeros(12,np.float32)
        self.k=0;self.track=[];self.fail=False;self.reason=None;self.pan_target=0.;self.tau=np.zeros(12)
        self.pan_tau=0.;self.max_pan_speed=0.;self.max_pan_torque=0.;self.max_locked_angle=0.;self.pan_work=0.
        self.rise=0.;self.events=[];self.phase="initial";self.support_force=np.zeros(6);self.setpoints=np.zeros(3)

    def support(self):
        d=self.d;feet=set();load=0.
        for n in range(d.ncon):
            a,b=d.contact[n].geom
            if a==self.platform and b in self.foot_ids:foot=b
            elif b==self.platform and a in self.foot_ids:foot=a
            else:continue
            feet.add(foot);mj.mj_contactForce(self.model,d,n,self.support_force);load+=abs(self.support_force[0])
        return len(feet),float(load)

    def step(self,cmd):
        d=self.d; sampled=self.k%5==0
        floor=self.h if d.qpos[0]>UP_DOOR else (float(d.qpos[self.slides[0]]) if d.qpos[0]>LOW_DOOR else 0.)
        if d.time>.3 and d.qpos[2]-floor<.13:
            self.fail=True;self.reason='lost_ground_clearance';return
        if sampled:
            feet,load=self.support();machine=[d.qpos[self.slides[0]],d.qvel[self.speeds[0]],*d.qpos[self.slides[1:]],feet,load,d.actuator_force[self.motors[0]]]
        super().step(cmd)
        if sampled:self.track[-1].extend(machine)
        if self.fail and not self.reason:self.reason='unstable_pose_or_corridor_exit'

    def mark(self,name,success=None):
        d=self.d;n,f=self.support()
        self.events.append(dict(event=name,time=float(d.time),pose=d.qpos[:7].tolist(),
                                pan=float(d.qpos[self.pq]),lift=float(d.qpos[self.slides[0]]),
                                doors=d.qpos[self.slides[1:]].tolist(),support_feet=n,support_N=f,ok=success))

    def locomotion(self,target_x):
        x,y=self.d.qpos[:2];yaw=self.yaw()
        vx=np.clip(1.8*(target_x-x),-.58,.68);vy=np.clip(-1.5*y,-.28,.28)
        return [np.cos(yaw)*vx+np.sin(yaw)*vy,-np.sin(yaw)*vx+np.cos(yaw)*vy,np.clip(-1.4*yaw,-.7,.7)]

    def walk(self,target_x):
        t0=self.d.time;duration=5+3.2*abs(target_x-self.d.qpos[0])
        while not self.fail and self.d.time<t0+duration:
            if abs(target_x-self.d.qpos[0])<.055 and abs(self.d.qpos[1])<.38:return True
            self.step(self.locomotion(target_x))
        if not self.reason:self.reason='walk_timeout'
        return False

    def machine(self,which,target,anchor):
        # Each control ramp is paid, includes acceleration and final settling,
        # and stops on the observed joint position at a physically open landing.
        speed=.72 if which==0 else 1.72
        start=self.d.time;index=self.slides[which];observed=float(self.d.qpos[index])
        duration=abs(target-observed)/speed+2.
        while self.d.time<start+duration and not self.fail:
            if abs(self.d.qpos[index]-target)<.017 and abs(self.d.qvel[self.speeds[which]])<.08:return True
            delta=np.clip(target-self.setpoints[which],-speed*.02,speed*.02)
            self.setpoints[which]+=delta
            self.d.ctrl[self.motors[which]]=self.setpoints[which]
            self.step(self.locomotion(anchor))
        if not self.reason:self.reason='actuator_timeout'
        return False

    def transfer(self,up):
        src,dst=(1,2) if up else (2,1);height=self.h if up else 0.
        entrance=-.48 if up else UP_DOOR+.48;exitx=UP_DOOR+.48 if up else -.48
        stage='ascend' if up else 'descend'
        if not self.walk(entrance):return False
        if not self.machine(src,2.26,entrance):return False
        self.mark(stage+'_entrance_open')
        if not self.walk(CENTER):return False
        self.mark(stage+'_boarded')
        if not self.machine(src,0.,CENTER):return False
        if max(abs(self.d.qpos[self.slides[1:]]))>.025:
            self.reason='gate_interlock';return False
        self.mark(stage+'_transport_start')
        if not self.machine(0,height,CENTER):return False
        self.mark(stage+'_transport_end')
        if not self.machine(dst,2.26,CENTER):return False
        if not self.walk(exitx):return False
        if not self.machine(dst,0.,exitx):return False
        self.mark(stage+'_exited')
        return True

    def scan(self,side):
        x=A_X if side==0 else B_X
        h=0 if side==0 else self.h;sgn=1 if side==0 else -1
        start=self.d.time;turned=False
        while self.d.time<start+3 and not self.fail:
            center=self.d.xpos[self.head]
            angle=math.atan2(sgn*1.65-center[1],x-center[0])-self.yaw()
            self.pan_target=float(np.clip(math.atan2(math.sin(angle),math.cos(angle)),-3.,3.))
            if abs(self.pan_target-self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:
                turned=True;break
            self.step(self.locomotion(x))
        rec=dict(side=side,turned=turned,started=start,time=float(self.d.time),bits=[-1,-1],receipts=[])
        if not turned:return rec
        mj.mj_forward(self.model,self.d)
        for ch,offset in enumerate((.32,.58)):
            site=self.model.site(f'inspection_ray_{ch}').id;origin=self.d.site_xpos[site].copy()
            rays=self.directions@self.d.site_xmat[site].reshape(3,3).T
            dt=np.divide(sgn*1.48-origin[1],rays[:,1],out=np.full(len(rays),-1.),where=abs(rays[:,1])>1e-9)
            intersects=origin+dt[:,None]*rays
            pix=int(np.argmin(np.where(dt>0,abs(intersects[:,2]-(h+offset)),np.inf)))
            cross=intersects[pix];direction=rays[pix];gid=np.array([-1],np.int32)
            dist=float(mj.mj_ray(self.model,self.d,origin,direction,None,1,self.head,gid))
            plane=float(sgn*(origin[1]+dist*direction[1])) if dist>=0 else None
            cover=bool(dt[pix]>0 and abs(cross[0]-x)<=.55-1e-6 and abs(cross[2]-h-offset)<=.045-1e-6)
            bit=1 if cover and plane is not None and abs(plane-1.48)<.025 else 0 if cover and plane is not None and abs(plane-1.90)<.025 else -1
            rec['bits'][ch]=bit;rec['receipts'].append(dict(origin=origin.tolist(),direction=direction.tolist(),distance=dist,
                elevation_deg=int(self.elevations[pix]),plane=plane,gauge_crossing=cross.tolist(),gauge_coverage=cover,bit=bit))
        return rec

    def route(self,c,terminal,tag):
        assert terminal in END and tag in TAGS
        self.setup(c);before=[];after=[];self.mark('start')
        def inspect(side,records):
            r=self.scan(side);records.append(r)
            if not r['turned']:return False
            self.mark('read_A' if side==0 else 'read_B')
            # Recenter the physical servo while maintaining checkpoint position.
            self.pan_target=0.;t0=self.d.time;station=A_X if side==0 else B_X
            while self.d.time<t0+3. and not self.fail:
                if abs(self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:return True
                self.step(self.locomotion(station))
            if not self.reason:self.reason='head_return_timeout'
            return False
        ok=True
        if tag in ('A','AB'):ok=inspect(0,before)
        if ok:ok=self.transfer(True) and self.walk(B_X)
        self.mark('service_before_request',bool(ok))
        if ok and tag in ('AB','B','BA'):ok=inspect(1,after)
        if ok and (tag=='BA' or terminal=='home'):
            ok=self.transfer(False) and self.walk(A_X)
            if ok and tag=='BA':ok=inspect(0,after)
            if ok and terminal=='up':ok=self.transfer(True)
        if ok:ok=self.walk(END[terminal])
        self.mark('finish',bool(ok))
        return dict(terminal=terminal,tag=tag,early_reads=before,late_reads=after,service=bool(ok and not self.fail),
            failure=bool(self.fail),failure_reason=self.reason,seconds=float(self.d.time),events=self.events),np.asarray(self.track,np.float32)

if __name__=='__main__':
    import json
    p=Building()
    for tag,terminal in [('N','up'),('AB','home'),('BA','up')]:
        r,tr=p.route(layout('dev',0),terminal,tag)
        print(terminal,tag,r['service'],r['failure_reason'],round(r['seconds'],2),[(e['event'],np.round(e['pose'][:3],2).tolist(),round(e['lift'],2)) for e in r['events']], flush=True)
        print([v['bits'] for v in r['early_reads']+r['late_reads']],flush=True)
        (HERE/'development'/f'dev0_{terminal}_{tag}.json').write_text(json.dumps(r))
