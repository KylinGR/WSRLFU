"""A physical, optional lateral inspection followed by a fresh decision on the paid RGB."""
from pathlib import Path
import sys,math,json
import numpy as np
HERE=Path(__file__).resolve().parent
WINDOW=HERE.parent/'transfer_window'
sys.path.insert(0,str(WINDOW))
from apparatus import Window,A_X,B_X,END,T,Reader,mj
from optics import features, decode, preview
from PIL import Image
SIDE_X=B_X+1.02
SIDE_Y=.68
class SideWindow(Window):
    def initialize(self,c):
        super().initialize(c)
        m=self.model
        wing=m.geom('wall_1_1')
        wing.pos[:]=[c['wing_x'],1.26,c['height']+.28]
        wing.size[:]=[.46,.060,.46];wing.rgba[:]=[.32,.34,.36,1.]
        pose=self.d.qpos.copy();vel=self.d.qvel.copy();drive=self.d.ctrl.copy()
        mj.mj_setConst(m,self.d)
        self.d.qpos[:]=pose;self.d.qvel[:]=vel;self.d.ctrl[:]=drive;mj.mj_forward(m,self.d)
    def capture(self,x,y,cam,kind,folder):
        super().capture(x,y,cam,kind,folder)
        receipt=self.receipts[-1]
        receipt['f']=features(np.asarray(Image.open(folder/(kind+'.png')))) if receipt['turned'] else [0]*5
        return receipt['f']
    def run_branch(self,c,choose,folder):
        self.initialize(c);self.mark('start');core=self.capture(A_X,0.,'nearcam','initial',folder)
        ok=not self.fail and self.transfer(True) and self.walk(B_X) and self.walk_xy(B_X,.68)
        q=self.capture(B_X,.68,'farcam','front',folder) if ok else [0]*5
        lead=c['lead'];decision=float(self.d.time);self.release_time=decision+lead
        act=choose('front',q,lead);first=act;self.mark('first_'+act,not self.fail);where=B_X;y=.68
        if ok and not self.fail and act=='side':
            ok=self.walk_xy(SIDE_X,SIDE_Y);where=SIDE_X;y=SIDE_Y
            q=self.capture(where,y,'farcam','side',folder) if ok else [0]*5
            act=choose('side',q,float(self.release_time-self.d.time));self.mark('second_'+act,not self.fail)
        fresh=None
        if ok and not self.fail and act=='wait':
            self.until(where,y,self.release_time+1.5);fresh=self.capture(where,y,'farcam','cargo',folder) if not self.fail else None
        if ok:ok=not self.fail and self.walk_xy(B_X,0.)
        if ok and act=='descend':
            ok=self.transfer(False) and self.walk(A_X)
            if ok:
                self.until(A_X,0.,self.release_time+1.5);fresh=self.capture(A_X,0.,'nearcam','cargo',folder) if not self.fail else None
                ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        final=choose('terminal',fresh,self.d.time) if ok and not self.fail else -1
        self.mark('finish',bool(ok));self.audit_sources()
        return dict(config=c,first=first,continuation=act,declared=int(final),completed=bool(ok and not self.fail),reason=self.reason,time=float(self.d.time),decision=decision,core=Reader(T)([core[0],core[4],core[2],core[3]]),receipts=self.receipts,events=self.events),np.asarray(self.track,np.float32)
def layout(split,i,typ,lead):
    base={'dev':1511100001,'fit':1511200001,'test':1511300001}[split];g=np.random.default_rng(base+i)
    k=i%3
    return dict(i=i,seed=base+i,cargo=typ,lead=float(lead),height=(2.4,2.7,3.)[(i//3)%3],
                mu=float(g.uniform(.77,.92)),light=float(g.uniform(.37,.91)),offset=float(g.uniform(-.018,.018)),yaw=float(g.uniform(-.028,.028)),
                shelf_x=float((4.30 if k==0 else 2.56)+g.uniform(-.025,.025)),wing_x=float((3.33 if k==2 else 6.25)+g.uniform(-.035,.035)))
def scripted(tag):
    def choose(stage,f,clock):
        if stage=='terminal':return decode(f) if f is not None else -1
        if stage=='front' and tag.startswith('s_'):return 'side'
        return tag.removeprefix('s_')
    return choose
