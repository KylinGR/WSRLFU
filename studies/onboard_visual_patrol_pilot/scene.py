"""Contact-bearing elevator mission with one head-mounted RGB camera and two passive industrial lamps."""
import hashlib,math,os,sys
from pathlib import Path
from xml.etree import ElementTree as ET
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'multifloor_patrol'))
from multifloor_scene import Building,A_X,B_X,END,mj,HEIGHT,TRACE
def xmlbox(parent,name,size,color):
    return ET.SubElement(parent,'geom',name=name,type='box',pos='0.01 0.01 0.01',size=' '.join(map(str,size)),rgba=' '.join(map(str,(*color,1))),contype='0',conaffinity='0',group='1')
def visual_feature(rgb):
    # Use only RGB in the central 62% of the field, never ground-truth pose or an object mask.
    h,w=rgb.shape[:2];p=rgb[h//5:4*h//5,w//5:4*w//5].astype(float)
    r,g,b=np.moveaxis(p,-1,0)
    return [int(np.count_nonzero((r-g>28)&(r-b>20)&(r>47))),
            int(np.count_nonzero((g-r>28)&(g-b>20)&(g>47)))]
def classifier(f,minimum=38,margin=15):
    r,g=f
    return (int(r>g) if max(f)>=minimum and abs(r-g)>=margin else -1)
class VisualFacility(Building):
    def __init__(self):
        super().__init__();root=ET.fromstring(self.xml);world=root.find('worldbody');head=world.find(".//body[@name='inspection_head']")
        ET.SubElement(head,'camera',name='onboard_rgb',pos='.09 0 .20',xyaxes='0 -1 0 0 0 1',fovy='42')
        for side in range(2):
            for n,s,col in [('bezel',(.116,.018,.091),(.18,.18,.18)),('led',(.089,.011,.059),(.2,.2,.2)),
                            ('slat',(.085,.015,.17),(.26,.26,.27)),('paint',(.023,.006,.016),(.6,.2,.1))]:
                xmlbox(world,n+str(side),s,col)
            ET.SubElement(world,'light',name='bay_light'+str(side),pos='0 0 1',dir='0 1 -.3',directional='false',
                          castshadow='false',diffuse='.4 .4 .4',specular='0 0 0')
        self.xml=ET.tostring(root,encoding='unicode');self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(self.model)
        self.base=self.model.body('base').id;self.head=self.model.body('inspection_head').id
        self.foot_ids={self.model.geom(n).id for n in ('FL','FR','RL','RR')};self.platform=self.model.geom('platform').id
        self.renderer=mj.Renderer(self.model,height=144,width=192)
    def setup_visual(self,c):
        m=self.model
        for side,(x,h,sign) in enumerate(((A_X,0,1),(B_X,c['height'],-1))):
            g=lambda stem:m.geom(stem+str(side))
            z=h+c['lamp_z'][side]
            for name,y in [('bezel',1.43),('led',1.397)]:g(name).pos[:]=[x,sign*y,z]
            # This stationary obstruction, including a smaller painted mark, is unchanged on return.
            slatx=x+c['slat'][side]
            g('slat').pos[:]=[slatx,sign*.86,z]
            g('paint').pos[:]=[slatx+.018,sign*.836,z-.011]
            led=([.94,.075,.055] if c['bits'][side] else [.055,.88,.075])
            decal=([.73,.075,.065] if c['paint'][side] else [.065,.71,.085])
            g('led').rgba[:3]=np.array(led)*c['exposure'][side]
            g('paint').rgba[:3]=np.array(decal)*c['exposure'][side]
            m.geom('back_'+str(side)).rgba[:3]=[.23,.24,.25]
            light=m.light('bay_light'+str(side));light.pos[:]=[x-.15,sign*.3,h+1.05];light.dir[:]=[0.,sign,-.25]
        super().setup({**c,'world':0});self.tape=[]
        for side in range(2):
            for obj in ('bezel','led','paint','slat'):
                g=m.geom(obj+str(side));assert np.allclose(self.d.geom_xpos[g.id],g.pos),obj
    def buy(self,side,loc,kind,out):
        x=(A_X,B_X)[side];sign=1 if side==0 else -1
        start=self.d.time;turned=False
        while self.d.time<start+3 and not self.fail:
            ctr=self.d.xpos[self.head]
            desired=math.atan2(sign*1.40-ctr[1],x-ctr[0])-self.yaw()
            self.pan_target=float(np.clip(math.atan2(math.sin(desired),math.cos(desired)),-3,3))
            if abs(self.pan_target-self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:
                turned=True;break
            self.step(self.locomotion(loc))
        if turned:
            self.renderer.update_scene(self.d,camera='onboard_rgb');im=self.renderer.render().copy()
            features=visual_feature(im)
            out.mkdir(parents=True,exist_ok=True);Image.fromarray(im).save(out/(kind+'.png'))
            raw=hashlib.sha256(im.tobytes()).hexdigest()
        else:features=[0,0];raw=None
        self.tape.append(dict(name=kind,features=features,time=float(self.d.time),turned=turned,
                              camera_pixel_sha256=raw,pose=self.d.qpos[:7].tolist()))
        self.mark('read_'+kind,turned)
        self.pan_target=0;start=self.d.time
        while self.d.time<start+3 and not self.fail:
            if abs(self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:return features
            self.step(self.locomotion(loc))
        self.fail=True;self.reason=self.reason or 'head_return_timeout';return features
    def run_job(self,c,policy,out,predict=classifier):
        self.setup_visual(c);self.mark('start');ok=True
        a=self.buy(0,A_X,'first',out)
        ok=not self.fail and self.transfer(True) and self.walk(B_X)
        upper=self.buy(1,B_X,'dispatch',out) if ok else [0,0]
        signs=[predict(a),predict(upper)]
        if policy=='force_return':need=True
        elif policy=='channel':need=signs[0]<0
        elif policy=='task':need=signs[0]<0 and signs[1]!=1
        elif policy=='no_return':need=False
        else:raise ValueError(policy)
        self.mark('visual_decision',bool(need));returned=bool(ok and not self.fail and need)
        final=list(signs)
        if returned:
            loc=A_X+.43
            ok=self.transfer(False) and self.walk(loc)
            if ok:
                new=self.buy(0,loc,'revisit',out);late=predict(new)
                if late>=0:final[0]=late
                ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        self.mark('finish',bool(ok));answer=1 if 1 in final else 0 if final==[0,0] else -1
        if not ok:answer=-1
        return dict(policy=policy,returned=returned,initial_signs=signs,final_signs=final,answer=answer,service=bool(ok and not self.fail),
                    elapsed=float(self.d.time),reason=self.reason,reads=self.tape,events=self.events),np.asarray(self.track,np.float32)
