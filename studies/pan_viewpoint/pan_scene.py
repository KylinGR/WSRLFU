"""Coupled free-base Go2 with a finite-torque pan mast and actual site rays."""
from pathlib import Path
import sys,math,xml.etree.ElementTree as ET
import numpy as np
import onnxruntime as ort
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dog_patrol_circuit'))
from pilot import Circuit,mj,rt
V=HERE.parent/'dog_passage/vendor'
STALL=4.1;OMEGA=46*2*math.pi/60;HEAD_MASS=.20;MOTOR_MASS=.082
class Pan(Circuit):
 def __init__(self,mode='pan'):
  assert mode in ['pan','body_locked'];self.mode=mode
  root=ET.parse(V/'unitree_go2/go2.xml').getroot();root.find('compiler').set('meshdir',str(V/'unitree_go2/assets'))
  defaults=root.find('default');pan_default=ET.SubElement(defaults,'default',{'class':'inspection'})
  ET.SubElement(pan_default,'joint',damping='.002',armature='.0002')
  ET.SubElement(pan_default,'geom',condim='3',friction='.6 .005 .0001')
  world=root.find('worldbody');base=world.find("body[@name='base']")
  housing=ET.SubElement(base,'body',name='pan_housing',pos='.26 0 -.025')
  ET.SubElement(housing,'geom',name='pan_motor_housing',type='box',pos='0 0 0',size='.01425 .017 .02325',mass=str(MOTOR_MASS),rgba='.3 .3 .32 1')
  head=ET.SubElement(base,'body',name='inspection_head',pos='.26 0 0',childclass='inspection')
  ET.SubElement(head,'joint',name='inspection_pan',type='hinge',axis='0 0 1',limited='true',range='-3.10 3.10')
  ET.SubElement(head,'geom',name='inspection_mast',type='capsule',fromto='0 0 0 0 0 .40',size='.018',mass=str(HEAD_MASS),rgba='.15 .3 .7 1')
  for j,z in enumerate([.14,.40]):ET.SubElement(head,'site',name=f'inspection_ray_{j}',pos=f'.060 0 {z}',size='.008',rgba='1 .2 .1 1')
  ET.SubElement(root.find('actuator'),'motor',name='inspection_motor',joint='inspection_pan',gear='1',ctrllimited='true',ctrlrange=f'-{STALL} {STALL}',forcelimited='true',forcerange=f'-{STALL} {STALL}')
  for k in root.findall('./keyframe/key'):
   k.set('qpos',k.get('qpos')+' 0');k.set('ctrl',k.get('ctrl')+' 0')
  for name,x in [('left',-3),('right',3)]:ET.SubElement(world,'geom',name=name,type='box',size='3 1 .12',pos=f'{x} 0 -.12',priority='3',condim='3',friction='.6 .005 .0001',rgba='.4 .45 .4 1')
  for j,sgn in enumerate([1,-1]):
   for name,x,sx in [('a',-2.75,1.58),('b',1.68,2.19)]:ET.SubElement(world,'geom',name=f'view_wall_{j}{name}',type='box',pos=f'{x} {sgn} .70',size=f'{sx} .1 .70',rgba='.5 .5 .5 1')
   ET.SubElement(world,'geom',name=f'view_back_{j}',type='box',pos=f'-.85 {2*sgn} .7',size='.70 .1 .7',rgba='.2 .6 .2 1')
   for k,z in enumerate([.32,.58]):ET.SubElement(world,'geom',name=f'view_panel_{j*2+k}',type='box',pos=f'-.85 {1.55*sgn} {z}',size='.55 .07 .045',rgba='.8 .2 .2 1')
  self.xml=ET.tostring(root,encoding='unicode');m=self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(m)
  self.base=m.body('base').id;self.mass0=float(m.body_mass[self.base]);self.floor=np.array([m.geom(k).id for k in ['left','right']]);self.foot_ids=[m.geom(k).id for k in ['FL','FR','RL','RR']];self.trunk=set(np.flatnonzero(m.geom_bodyid==self.base));self.head=m.body('inspection_head').id
  assert abs(float(m.body_mass[m.body('pan_housing').id])-MOTOR_MASS)<1e-8
  assert abs(float(m.body_mass[self.head])-HEAD_MASS)<1e-8
  assert [m.joint(i).name for i in range(1,13)]==list(rt.ROBOT_ORDER)
  self.pq=int(m.joint('inspection_pan').qposadr.item());self.pv=int(m.joint('inspection_pan').dofadr.item());self.pa=m.actuator('inspection_motor').id
  assert (self.pq,self.pv,self.pa)==(19,18,12);assert m.nu==13 and m.nv==19 and m.nq==20
  opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1;self.policy=rt.Go2Policy.__new__(rt.Go2Policy);self.policy.sess=ort.InferenceSession(str(V/'go2_policy.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
  self.default=rt.DEFAULT_ISAAC[rt.ISAAC_TO_ROBOT];self.decim=int(round(.02/m.opt.timestep));assert abs(self.decim*m.opt.timestep-.02)<1e-8;self.heading=np.empty(9);self.velocity=np.empty(6)
 def yaw(self):
  mj.mju_quat2Mat(self.heading,self.d.qpos[3:7]);R=self.heading.reshape(3,3);return math.atan2(R[1,0],R[0,0])
 def setup(self,c):
  m,d=self.model,self.d;self.rise=c['rise'];m.geom_friction[self.floor,0]=[.9,c['mu']];m.geom_pos[self.floor[1],2]=-.12+c['rise'];mj.mj_setConst(m,d);mj.mj_resetData(m,d)
  d.qpos[:7]=[-.85,c['offset'],.42,np.cos(c['yaw']/2),0,0,np.sin(c['yaw']/2)];d.qpos[7:19]=self.default;d.qpos[self.pq]=0
  for bit in range(4):m.geom(f'view_panel_{bit}').pos[2]=(.32,.58)[bit%2] if c['world']&(1<<bit) else -.20
  mj.mj_forward(m,d);self.policy.prev_action=np.zeros(12,np.float32);self.k=0;self.track=[];self.fail=False;self.pan_target=0.;self.tau=np.zeros(12);self.pan_tau=0.;self.max_pan_speed=0.;self.max_pan_torque=0.;self.max_locked_angle=0.;self.pan_work=0.;self.arrivals=[]
 def step(self,cmd):
  m,d=self.model,self.d;mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,self.base,self.velocity,0)
  target=self.policy.step(quat=d.qpos[3:7],ang_vel_world=self.velocity[:3],lin_vel_world=self.velocity[3:],joint_pos_robot=d.qpos[7:19],joint_vel_robot=d.qvel[6:18],command=np.asarray(cmd))
  if self.k%5==0:
   yaw=self.yaw();R=self.heading.reshape(3,3);row=[d.time,*d.qpos[:3],R[2,2],yaw,*self.velocity,d.qpos[self.pq],d.qvel[self.pv],self.pan_tau];self.track.append(row);self.fail=d.time>.3 and (row[3]-(self.rise if row[1]>0 else 0)<.15 or row[4]<.55 or abs(row[2])>1.)
  if self.fail:return
  for _ in range(self.decim):
   qv=d.qvel[6:18];tau=rt.KP*(target-d.qpos[7:19])-rt.KV*qv;upper=np.clip(33.5*(1-qv/21),0,33.5);lower=np.clip(-33.5*(1+qv/21),-33.5,0);self.tau=np.clip(tau,lower,upper);d.ctrl[:12]=self.tau
   q=float(d.qpos[self.pq]);v=float(d.qvel[self.pv]);speed=np.clip(8*(self.pan_target-q),-OMEGA,OMEGA);desired=.04*(speed-v)
   hi=np.clip(STALL*(1-v/OMEGA),0,STALL);lo=np.clip(-STALL*(1+v/OMEGA),-STALL,0);self.pan_tau=float(np.clip(desired,lo,hi));d.ctrl[self.pa]=self.pan_tau
   self.max_pan_speed=max(self.max_pan_speed,abs(v));self.max_pan_torque=max(self.max_pan_torque,abs(self.pan_tau));self.pan_work+=abs(self.pan_tau*v)*m.opt.timestep
   if self.mode=='body_locked':self.max_locked_angle=max(self.max_locked_angle,abs(q))
   mj.mj_step(m,d)
  self.k+=1
 def face(self,angle,target=None):
  t0=self.d.time
  while self.d.time<t0+9 and not self.fail:
   desired=angle if target is None else math.atan2(target[1]-self.d.qpos[1],target[0]-self.d.qpos[0]);err=math.atan2(math.sin(desired-self.yaw()),math.cos(desired-self.yaw()))
   if abs(err)<.08:return True
   self.step([0,0,math.copysign(1.2,err)])
  return False
 def head_to(self,side=None):
  t0=self.d.time
  while self.d.time<t0+3 and not self.fail:
   if side is None:self.pan_target=0.
   else:
    # Known target location only; never inspect the hidden panel state.
    center=self.d.xpos[self.head];aim=math.atan2((1 if side==0 else -1)*1.65-center[1],-.85-center[0]);target=math.atan2(math.sin(aim-self.yaw()),math.cos(aim-self.yaw()));self.pan_target=float(np.clip(target,-3.0,3.0))
   if abs(self.pan_target-self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:return True
   self.step([0,0,0])
  return False
 def acquire(self,side):
  start=float(self.d.time)
  turned=self.head_to(side) if self.mode=='pan' else self.face((1 if side==0 else -1)*math.pi/2,target=(-.85,(1 if side==0 else -1)*1.65))
  rec={'side':side,'started':start,'time':float(self.d.time),'turned':bool(turned),'bits':[-1,-1],'receipts':[],'body_yaw':self.yaw(),'pan_angle':float(self.d.qpos[self.pq]),'pan_velocity':float(self.d.qvel[self.pv])}
  if not turned:return rec
  mj.mj_forward(self.model,self.d);sgn=1 if side==0 else -1
  for channel,z in enumerate([.32,.58]):
   sid=self.model.site(f'inspection_ray_{channel}').id;origin=self.d.site_xpos[sid].copy();basis=self.d.site_xmat[sid].reshape(3,3);sgn=1 if side==0 else -1
   # A fixed bank of elevation pixels. Select the pixel geometrically closest to
   # the registered gauge center before observing any range. All directions
   # remain in the actual moving sensor frame; each bay still costs one view.
   choices=[]
   for elevation in range(-25,11):
    rad=math.radians(elevation);direction=basis@np.array([math.cos(rad),0.,math.sin(rad)])
    t=(sgn*1.48-origin[1])/direction[1] if abs(direction[1])>1e-9 else -1.
    cross=origin+t*direction
    choices.append((abs(cross[2]-z) if t>0 else math.inf,elevation,direction))
   _,pixel,direction=min(choices,key=lambda x:(x[0],x[1]));gid=np.array([-1],dtype=np.int32)
   distance=float(mj.mj_ray(self.model,self.d,origin,direction,None,1,self.head,gid));plane=float(sgn*(origin[1]+distance*direction[1])) if distance>=0 else None
   t=(sgn*1.48-origin[1])/direction[1] if abs(direction[1])>1e-9 else -1.;cross=origin+t*direction;valid=bool(t>0 and abs(cross[0]+.85)<=.55-1e-6 and abs(cross[2]-z)<=.045-1e-6)
   bit=1 if valid and plane is not None and abs(plane-1.48)<.025 else 0 if valid and plane is not None and abs(plane-1.90)<.025 else -1
   rec['bits'][channel]=bit;rec['receipts'].append({'elevation_deg':pixel,'origin':origin.tolist(),'direction':direction.tolist(),'distance':distance,'plane':plane,'gauge_crossing':cross.tolist(),'gauge_coverage':valid,'bit':bit})
  return rec
 def home(self):return self.head_to(None) if self.mode=='pan' else self.face(0.)
 def branch(self,c,early,late):
  self.setup(c);events=[];first=[];second=[];ok=True;local=False
  def mark(label):events.append({'event':label,'time':float(self.d.time),'pose':self.d.qpos[:7].tolist(),'pan':float(self.d.qpos[self.pq])})
  def views(order,into):
   nonlocal ok
   for side in order:
    rec=self.acquire(side);into.append(rec)
    if not rec['turned'] or self.fail:ok=False;return
  mark('start');views(early,first)
  if early and ok:ok=self.home()
  mark('departure');dest=-.85+c['length']
  if ok and not self.fail:local=self.leg(dest,1)
  mark('service_before_request')
  if late and ok and local and not self.fail:
   ok=self.turn(-1) and self.leg(-.85,-1);mark('at_opening_again')
   if ok:views(late,second)
   if ok:ok=self.home()
   if ok and not self.fail:ok=self.turn(1)
   if ok and not self.fail:local=self.leg(dest,1)
  elif late:ok=False
  mark('finish')
  rec={'mode':self.mode,'early':list(early),'late':list(late),'early_reads':first,'late_reads':second,'seconds':float(self.d.time),'service':bool(ok and local and not self.fail),'failure':bool(self.fail),'events':events,'max_pan_speed':self.max_pan_speed,'max_pan_torque':self.max_pan_torque,'max_locked_angle':self.max_locked_angle,'pan_absolute_work_J':self.pan_work}
  return rec,np.array(self.track,dtype=np.float32)
def layout(i):
 r=np.random.default_rng(1235100001+i);return {'i':i,'seed':1235100001+i,'world':int(r.integers(16)),'mu':float(r.uniform(.72,.92)),'rise':float(r.uniform(0,.012)),'offset':float(r.uniform(-.02,.02)),'yaw':float(r.uniform(-.025,.025)),'length':(.65,1.05,1.55)[i%3]}
if __name__=='__main__':
 import json,time
 start=time.monotonic();branches=[((),()),((0,),()),((0,1),()),((),(0,)),((),(0,1))]
 for mode in ['pan','body_locked']:
  s=Pan(mode)
  for i in range(6):
   c=layout(i);rows={}
   for e,l in branches:
    result,trace=s.branch(c,e,l);key=''.join(map(str,e))+'|'+''.join(map(str,l));rows[key]=result;np.save(HERE/'development'/f'v3_{mode}_{i}_{key.replace("|","-")}.npy',trace)
    print(mode,i,c['world'],key,result['service'],round(result['seconds'],2),[z['bits'] for z in result['early_reads']+result['late_reads']],round(result['max_pan_speed'],3),flush=True)
   (HERE/'development'/f'v3_{mode}_{i}.json').write_text(json.dumps({'config':c,'rows':rows},indent=2)+'\n')
 print('elapsed_wall_s',time.monotonic()-start)
