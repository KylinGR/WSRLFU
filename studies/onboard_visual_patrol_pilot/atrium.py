"""Use a real on-board rendered view of one downstairs freight berth from two floors."""
from pathlib import Path
from xml.etree import ElementTree as ET
import hashlib,math
import numpy as np
from scipy.ndimage import label,find_objects
from PIL import Image
from scene import HERE,Building,A_X,B_X,END,mj,TRACE
DOCK_Y=3.5;MARKER='0.93 0.035 0.80 1';POS=.0;EMPTY=1.68
def add_box(parent,name,pos,half,color,mass=None):
    attrs=dict(name=name,type='box',pos=' '.join(map(str,pos)),size=' '.join(map(str,half)),rgba=color,contype='0',conaffinity='0')
    if mass is not None:attrs['mass']=str(mass)
    return ET.SubElement(parent,'geom',attrs)
def observe(frame):
    rgb=frame.astype(float);R,G,B=np.moveaxis(rgb,-1,0);h,w=R.shape
    mag=(R-G>35)&(B-G>25)&(R>60)&(B>45);mag[:int(.15*h)]=False;mag[int(.93*h):]=False
    lab,n=label(mag);parts=[]
    for i,sl in enumerate(find_objects(lab),1):
        if sl is None or np.count_nonzero(lab[sl]==i)<2:continue
        parts.append((sl[1].start,sl[1].stop,sl[0].start,sl[0].stop))
    if len(parts)<2:return [0,0,len(parts),0]
    x=min(q[0] for q in parts);X=max(q[1] for q in parts);y=min(q[2] for q in parts);Y=max(q[3] for q in parts)
    span=X-x
    if span<7:return [0,0,len(parts),span]
    crop=np.s_[max(0,int(y-.7*span)):min(h,int(Y+.30*span)+1),x:X]
    red,green,blue=R[crop],G[crop],B[crop]
    orange=(red-green>17)&(green-blue>13)&(red>60)
    blue_marker=(blue-red>26)&(blue-green>16)&(blue>53)
    return [int(orange.sum()),int(blue_marker.sum()),len(parts),span]
def read_class(feat):
    orange,blue,markers,width=feat
    if markers<2 or width<7:return -1
    if orange>=max(5,.045*width**2):return 1
    if blue>=max(5,.040*width**2) and orange<max(3,.015*width**2):return 0
    return -1
class Atrium(Building):
    def __init__(self):
        super().__init__();root=ET.fromstring(self.xml);world=root.find('worldbody');head=world.find(".//body[@name='inspection_head']")
        for name,tilt in [('nearcam',7.),('farcam',31.)]:
            pitch=math.radians(tilt);ET.SubElement(head,'camera',name=name,pos='.095 0 .23',xyaxes=f'0 -1 0 {math.sin(pitch)} 0 {math.cos(pitch)}',fovy='48')
        for name in ('wall_0_0','wall_0_1','back_0'):
            g=world.find(f"geom[@name='{name}']");xyz=g.get('pos').split();xyz[0]='-5.2';g.set('pos',' '.join(xyz))
        add_box(world,'concrete_dock',(A_X+.7,2.85,-.08),(2.0,1.58,.08),'.48 .47 .43 1')
        add_box(world,'blue_stencil',(A_X,DOCK_Y,.022),(.38,.34,.022),'.035 .22 .95 1')
        for j,(x,y) in enumerate([(-.42,-.31),(.42,-.31),(-.42,.31),(.42,.31)]):
            add_box(world,'berth_bollard'+str(j),(A_X+x,DOCK_Y+y,.17),(.043,.043,.17),MARKER)
        b=ET.SubElement(world,'body',name='freight_carriage',pos=f'{A_X} {DOCK_Y} .045')
        ET.SubElement(b,'joint',name='freight_rail',type='slide',axis='1 0 0',limited='true',range='-.04 1.73',damping='3')
        add_box(b,'cargo_deck',(0,0,.075),(.29,.25,.055),'.30 .19 .10 1',3.0)
        add_box(b,'cargo_crate',(0,0,.29),(.265,.22,.155),'.96 .46 .034 1',8.)
        for z in (.16,.40):
            add_box(b,'cargo_strap_'+str(z),(0,-.228,z),(.264,.009,.011),'.27 .21 .12 1',.05)
        add_box(world,'upper_opaque_shelf',(B_X-.62,1.24,2.75),(.39,.055,.49),'.29 .32 .35 1')
        for dy in (-.18,.18):
            add_box(world,'guide_'+str(dy),(A_X+.84,DOCK_Y+dy,.018),(1.17,.024,.017),'.21 .21 .22 1')
        for n in ('concrete_dock','upper_opaque_shelf'):
            g=world.find(f"geom[@name='{n}']");g.set('contype','1');g.set('conaffinity','1')
        for g in b.findall('geom'):
            g.set('contype','1');g.set('conaffinity','1')
        for dx in (-.22,.22):
            for dy in (-.18,.18):
                ET.SubElement(b,'geom',name=f'cargo_wheel_{dx}_{dy}',type='cylinder',pos=f'{dx} {dy} .054',size='.061 .027',euler='1.5707963268 0 0',rgba='.10 .10 .10 1',mass='.18')
        light=ET.SubElement(world,'light',name='dock_luminaire',pos=f'{A_X} 2.5 3.8',dir='0 .15 -1',diffuse='.72 .72 .72',specular='0 0 0')
        ET.SubElement(root.find('actuator'),'position',name='forklift_drive',joint='freight_rail',kp='300',kv='85',forcerange='-190 190',forcelimited='true')
        for k in root.findall('./keyframe/key'):
            k.set('qpos',k.get('qpos')+' 0');k.set('ctrl',k.get('ctrl')+' 0')
        self.xml=ET.tostring(root,encoding='unicode');m=self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(m)
        self.base=m.body('base').id;self.head=m.body('inspection_head').id;self.foot_ids={m.geom(k).id for k in ('FL','FR','RL','RR')};self.platform=m.geom('platform').id
        self.rail=int(m.joint('freight_rail').qposadr.item());self.drive=m.actuator('forklift_drive').id
        self.render=mj.Renderer(m,height=192,width=256)
    def reset(self,c):
        shelf=self.model.geom('upper_opaque_shelf');shelf.pos[:]=[max(c['shelf_x'],2.49),1.24,c['height']+.26];e=c['light'];self.model.light('dock_luminaire').diffuse[:]=[e,e,e]
        super().setup({**c,'world':0});self.armed=False;self.changed=False;self.change_time=None
        self.new=c['new'];self.d.qpos[self.rail]=POS if c['old'] else EMPTY;self.d.ctrl[self.drive]=self.d.qpos[self.rail];mj.mj_forward(self.model,self.d)
        assert np.allclose(self.d.geom_xpos[shelf.id],shelf.pos)
        self.tape=[];self._audit_poses=[]
    def step(self,cmd):
        if self.armed and not self.changed and self.d.qpos[self.slides[0]]>.30*self.h:
            self.d.ctrl[self.drive]=POS if self.new else EMPTY;self.changed=True;self.change_time=float(self.d.time)
        n=len(self.track);super().step(cmd)
        if len(self.track)>n:self.track[-1].extend([self.d.qpos[self.rail],self.d.ctrl[self.drive]])
    def hold(self,x,y):
        cmd=self.locomotion(x);cmd[1]=float(np.clip(1.5*(y-self.d.qpos[1]),-.58,.58));return cmd
    def walk_xy(self,x,y):
        start=self.d.time
        while self.d.time<start+10 and not self.fail:
            if abs(x-self.d.qpos[0])<.075 and abs(y-self.d.qpos[1])<.065:return True
            self.step(self.hold(x,y))
        self.reason=self.reason or 'off_center_walk_timeout';return False
    def buy(self,x,y,camera,kind,out):
        d=self.d;start=d.time;turned=False
        while d.time<start+4. and not self.fail:
            ctr=d.xpos[self.head];a=math.atan2(DOCK_Y-ctr[1],A_X-ctr[0])-self.yaw()
            self.pan_target=float(np.clip(math.atan2(math.sin(a),math.cos(a)),-3,3))
            if abs(self.pan_target-d.qpos[self.pq])<.035 and abs(d.qvel[self.pv])<.15:
                turned=True;break
            self.step(self.hold(x,y))
        f=[0,0,0,0];sha=None
        if turned:
            self.render.update_scene(d,camera=camera);im=self.render.render().copy();f=observe(im)
            out.mkdir(parents=True,exist_ok=True);Image.fromarray(im).save(out/(kind+'.png'));sha=hashlib.sha256(im.tobytes()).hexdigest()
        self._audit_poses.append((camera,d.qpos.copy(),turned))
        self.tape.append(dict(kind=kind,feat=f,time=float(d.time),base=d.qpos[:7].tolist(),rail_actual=float(d.qpos[self.rail]),sha=sha,turned=turned))
        self.mark('RGB_'+kind,turned);self.pan_target=0.;start=d.time
        while d.time<start+4 and not self.fail:
            if abs(d.qpos[self.pq])<.035 and abs(d.qvel[self.pv])<.15:return f
            self.step(self.hold(x,y))
        self.fail=True;self.reason=self.reason or 'camera_restore_timeout';return f
    def audit_read_visibility(self):
        # Called only after the final report and robot path have been fixed.
        last=self.d.qpos.copy();m=self.model
        crate=m.geom('cargo_crate').id;blue=m.geom('blue_stencil').id
        self.render.enable_segmentation_rendering()
        for (cam,pose,turned),receipt in zip(self._audit_poses,self.tape):
            pix=[0,0]
            if turned:
                self.d.qpos[:]=pose;mj.mj_forward(m,self.d)
                self.render.update_scene(self.d,camera=cam);seg=self.render.render()
                obj=seg[:,:,0];geom=seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)
                pix=[int(np.count_nonzero(geom&(obj==k))) for k in (blue,crate)]
            receipt['audit_pixels_clear_occupied']=pix
        self.render.disable_segmentation_rendering();self.d.qpos[:]=last;mj.mj_forward(m,self.d)
    def mission(self,c,policy,out,predict=read_class):
        self.reset(c);self.mark('start');old=self.buy(A_X,0.,'nearcam','historical',out);self.armed=True
        ok=not self.fail and self.transfer(True) and self.walk(B_X) and self.walk_xy(B_X,.68)
        far=self.buy(B_X,.68,'farcam','balcony',out) if ok else [0,0,0,0]
        current=predict(far);historical=predict(old)
        if callable(policy):returning,declared=policy(old,far);name=policy.name
        else:
            name=policy;returning=policy=='always' or (policy=='selective' and current<0)
            declared=historical if policy=='carry' and current<0 else current
        returning=bool(returning and ok and not self.fail);self.mark('onboard_decision',returning)
        if ok:ok=self.walk_xy(B_X,0.)
        late=None
        if ok and returning:
            ok=self.transfer(False) and self.walk(A_X)
            if ok:
                late=self.buy(A_X,0.,'nearcam','dock_return',out);declared=(policy.after(old,far,late) if callable(policy) else predict(late))
                ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        self.mark('finish',bool(ok));self.audit_read_visibility()
        return dict(policy=name,returned=returning,declared=int(declared if ok and not self.fail else -1),service=bool(ok and not self.fail),elapsed=float(self.d.time),
                    reason=self.reason,rail_final=float(self.d.qpos[self.rail]),change_time=self.change_time,early=historical,balcony=current,reads=self.tape,events=self.events),np.asarray(self.track,np.float32)
