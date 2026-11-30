"""A two-storey Go2 inspecting a real simulated short-lived loading window."""
from pathlib import Path
import sys,hashlib,math,json
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'onboard_visual_patrol_pilot'
sys.path.insert(0,str(OLD))
from atrium import Atrium,DOCK_Y,A_X,B_X,END,add_box,observe,mj
from fitted import Reader
T=json.loads((OLD/'fit.json').read_text())['threshold']
def crop_masks(a):
    R,G,B=np.moveaxis(a.astype(float),-1,0);h,w=R.shape
    mag=(R-G>35)&(B-G>25)&(R>60)&(B>45);mag[:int(.15*h),:]=False;mag[int(.93*h):,:]=False
    lab,n=label(mag);parts=[]
    for j,s in enumerate(find_objects(lab),1):
        if s is not None and np.count_nonzero(lab[s]==j)>=2:parts.append(s)
    hit=np.zeros((h,w),bool);span=0
    if len(parts)>=2:
        l=min(s[1].start for s in parts);r=max(s[1].stop for s in parts);v=min(s[0].start for s in parts);V=max(s[0].stop for s in parts);span=r-l
        if span>=7:hit[max(0,int(v-.7*span)):min(h,int(V+.3*span)+1),l:r]=True
    return (hit&(R-G>24)&(G-B>13)&(R>59),hit&(G-R>25)&(G-B>17)&(G>49),len(parts),span)
def rgb_features(a):
    o,g,n,w=crop_masks(a)
    return [int(o.sum()),int(g.sum()),n,w,observe(a)[1]]
def decode(f):
    orange,green,num,span,blue=f
    if num<2 or span<7:return -1
    floor=max(12,.035*span*span)
    if max(orange,green)<floor or abs(orange-green)<max(8,.025*span*span):return -1
    return int(green>orange)
def preview(f):
    return f[2]>=2 and f[3]>=7 and f[4]>=max(7,.022*f[3]**2)
class Window(Atrium):
    def __init__(self):
        super().__init__();self.render.close();root=ET.fromstring(self.xml);world=root.find('worldbody')
        cart=world.find("body[@name='freight_carriage']")
        for g in cart.findall('geom'):
            if g.get('name','').startswith(('cargo_crate','cargo_strap')):g.set('rgba','0 0 0 0')
        # The old collision volume and all inertias are identical in both worlds.
        g=add_box(cart,'corrugated_carton',(0,0,.28),(.267,.21,.167),'.99 .47 .035 1',0)
        ET.SubElement(cart,'geom',name='green_drum',type='cylinder',pos='0 0 .269',size='.23 .165',rgba='.08 .84 .32 1',mass='0',contype='0',conaffinity='0')
        for name,pos,sz in [('shed_front',(A_X+1.57,DOCK_Y-.49,.47),(.83,.035,.47)),('shed_back',(A_X+1.57,DOCK_Y+.49,.47),(.83,.035,.47)),('shed_end',(A_X+2.39,DOCK_Y,.47),(.035,.51,.47)),('shed_roof',(A_X+1.57,DOCK_Y,.95),(.86,.54,.04))]:
            add_box(world,name,pos,sz,'.27 .29 .31 1')
        self.xml=ET.tostring(root,encoding='unicode');m=self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(m)
        self.base=m.body('base').id;self.head=m.body('inspection_head').id;self.foot_ids={m.geom(k).id for k in ('FL','FR','RL','RR')};self.platform=m.geom('platform').id
        self.rail=int(m.joint('freight_rail').qposadr.item());self.drive=m.actuator('forklift_drive').id
        self.render=mj.Renderer(m,height=192,width=256)
        self.render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        self.render.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
    def initialize(self,c):
        super().reset({**c,'world':0,'old':0,'new':0});self.release_time=None
        self.sign=c['cargo'];self.model.geom('green_drum').rgba[3]=float(self.sign==1);self.model.geom('corrugated_carton').rgba[3]=float(self.sign==0)
        self.cart_log=[];self.receipts=[];self.poses=[]
    def step(self,cmd):
        if self.release_time is not None:
            t=self.d.time-self.release_time
            self.d.ctrl[self.drive]=0. if 0<=t<6.5 else 1.68
        super().step(cmd)
        if self.k%5==0:self.cart_log.append([self.d.time,self.d.qpos[self.rail],self.d.ctrl[self.drive]])
    def capture(self,x,y,cam,kind,folder):
        self.buy(x,y,cam,kind,folder)
        q=self.tape[-1];im=np.asarray(Image.open(folder/(kind+'.png'))) if q['turned'] else None
        f=rgb_features(im) if im is not None else [0]*5
        cam,pose,turned=self._audit_poses[-1]
        self.receipts.append(dict(kind=kind,time=q['time'],raw_sha=q['sha'],turned=q['turned'],f=f))
        return f
    def until(self,x,y,when):
        while self.d.time<when and not self.fail:self.step(self.hold(x,y))
    def audit_sources(self):
        last=self.d.qpos.copy();m=self.model;self.render.enable_segmentation_rendering()
        for (cam,pose,ok),q in zip(self._audit_poses,self.receipts):
            pixels=[0,0,0]
            if ok:
                self.d.qpos[:]=pose;mj.mj_forward(m,self.d);self.render.update_scene(self.d,camera=cam);a=self.render.render()
                for j,k in enumerate(('corrugated_carton','green_drum','blue_stencil')):
                    pixels[j]=int(np.count_nonzero((a[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(a[:,:,0]==m.geom(k).id)))
            q['source_pixels']=pixels;q['rail']=float(pose[self.rail]);q['camera_xyz']=self.d.cam_xpos[m.camera(cam).id].tolist() if ok else None
        self.render.disable_segmentation_rendering();self.d.qpos[:]=last;mj.mj_forward(m,self.d)
    def run(self,c,policy,folder):
        self.initialize(c);self.mark('start');initial=self.capture(A_X,0.,'nearcam','initial',folder)
        ok=not self.fail and self.transfer(True) and self.walk(B_X) and self.walk_xy(B_X,.68)
        peek=self.capture(B_X,.68,'farcam','preview',folder) if ok else [0]*5
        lead=c['lead'];decision=float(self.d.time);self.release_time=decision+lead
        action=str(policy(peek,lead));self.mark('choose_'+action,not self.fail)
        pred=-1;f=None
        if ok and not self.fail and action=='wait':
            self.until(B_X,.68,self.release_time+1.5);f=self.capture(B_X,.68,'farcam','window',folder) if not self.fail else None
        if ok:ok=not self.fail and self.walk_xy(B_X,0.)
        if ok and action=='descend':
            ok=self.transfer(False) and self.walk(A_X)
            if ok:
                self.until(A_X,0.,self.release_time+1.5);f=self.capture(A_X,0.,'nearcam','window',folder) if not self.fail else None
                ok=not self.fail and self.transfer(True)
        if ok and action=='late':
            self.until(B_X,0.,self.release_time+11.)
            ok=not self.fail and self.walk_xy(B_X,.68)
            if ok:
                self.capture(B_X,.68,'farcam','late_upper',folder)
                ok=not self.fail and self.walk_xy(B_X,0.) and self.transfer(False) and self.walk(A_X)
            if ok:f=self.capture(A_X,0.,'nearcam','window',folder);ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        if f is not None:pred=decode(f)
        self.mark('finish',bool(ok));self.audit_sources()
        return dict(assignment=c,action=action,initial=Reader(T)([initial[0],initial[4],initial[2],initial[3]]),prediction=pred if ok else -1,
                    completed=bool(ok and not self.fail),reason=self.reason,decision=decision,elapsed=float(self.d.time),receipts=self.receipts,events=self.events),np.asarray(self.track,np.float32)
def layout(split,i,cargo,schedule):
    first={'dev':1503100001,'fit':1503200001,'test':1503300001}[split];g=np.random.default_rng(first+i)
    opened=(i%2==0)
    return dict(layout=i,seed=first+i,cargo=cargo,lead=(5.,26.)[schedule],shelf_x=(4.32 if opened else 2.56)+float(g.uniform(-.035,.035)),height=(2.4,2.7,3.)[(i//2)%3],mu=float(g.uniform(.77,.91)),light=float(g.uniform(.34,.93)),offset=float(g.uniform(-.022,.022)),yaw=float(g.uniform(-.03,.03)))
