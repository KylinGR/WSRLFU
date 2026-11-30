"""Continuous two-storey inspection with a paid balcony image and a paid physical lift readiness probe."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ALIAS=HERE.parent/'rgb_alias_patrol'
sys.path.insert(0,str(ALIAS))
import importlib.util
specmod=importlib.util.spec_from_file_location("source_fixed_optics",ALIAS/"native.py")
base=importlib.util.module_from_spec(specmod);specmod.loader.exec_module(base)
from physical import A_X,B_X,END,SIDE_X,SIDE_Y,T,Reader,mj
from optics import decode,preview
from multifloor_scene import UP_DOOR

DIRECT=('pass','wait','descend')
PREFIX=((),('side',),('probe',),('side','probe'),('probe','side'))
PATHS=tuple(q+(a,) for q in PREFIX for a in DIRECT)
START={'dev':1710100019,'fit':1710200019,'test':1710300019}
COUNT={'dev':2,'fit':12,'test':30}
ANCHOR=UP_DOOR+.65

def config(split,i,wing,cargo,late):
    g=np.random.default_rng(START[split]+i)
    return dict(i=i,seed=START[split]+i,shutter=wing,cargo=cargo,late=late,lead=31.,height=(2.4,2.7,3.)[i%3],
      mu=float(g.uniform(.77,.92)),light=float(g.uniform(.37,.91)),offset=float(g.uniform(-.018,.018)),
      yaw=float(g.uniform(-.028,.028)),shelf_x=float(2.56+g.uniform(-.025,.025)),
      wing_x=float((3.33 if wing else 6.25)+g.uniform(-.035,.035)),design='fixed_optics')

class ProbeWindow(base.AliasScene):
    def initialize(self,c):
        self.unlock_at=None
        self.beams=[]
        super().initialize(c)

    def machine(self,which,target,anchor):
        if which==2 and target>1 and self.unlock_at is not None and self.d.time<self.unlock_at:
            self.mark('requested_landing_interlocked')
            self.until(anchor,0.,self.unlock_at)
        return super().machine(which,target,anchor)

    def range_sample(self):
        rotation=self.d.xmat[self.base].reshape(3,3)
        origin=self.d.xpos[self.base]+rotation@np.array([-.30,0.,.12])
        direction=np.ascontiguousarray(rotation@np.array([-1.,0.,0.]))
        gid=np.full(1,-1,np.int32)
        distance=float(mj.mj_ray(self.model,self.d,origin,direction,None,1,self.base,gid))
        self.beams.append(dict(time=float(self.d.time),distance=distance,hit=int(gid[0]),door=float(self.d.qpos[self.slides[2]]),origin=origin.tolist(),direction=direction.tolist()))
        return distance

    def probe(self):
        t=self.d.time;initial=self.range_sample()
        # A blocked elevator controller holds its real gate drive at zero until its scheduled availability.
        # The sensor sees the reflected range only. Hit identity and joint state are retained solely for audit.
        for opening,seconds in ((True,1.2),(False,2.0)):
            stop=self.d.time+seconds-.00001
            while self.d.time<stop and not self.fail:
                allowed=self.unlock_at is None or self.d.time>=self.unlock_at
                goal=2.26 if opening and allowed else 0.
                self.setpoints[2]+=np.clip(goal-self.setpoints[2],-.0344,.0344)
                self.d.ctrl[self.motors[2]]=self.setpoints[2]
                self.step(self.locomotion(ANCHOR))
            if opening:
                later=self.range_sample()
        self.mark('paid_gate_range')
        return int((later<0 or later-initial>.48) and 0<=initial<1.),float(self.d.time-t)

    def execute(self,c,choose,out):
        self.initialize(c)
        self.mark('start')
        first=self.capture(A_X,0.,'nearcam','initial',out)
        ok=not self.fail and self.transfer(True) and self.walk(B_X) and self.walk_xy(B_X,.68)
        f=self.capture(B_X,.68,'farcam','front',out) if ok else [0]*5
        t=float(self.d.time)
        self.release_time=t+31.
        self.unlock_at=t+44. if c['late'] else t
        current=(B_X,.68);where=(B_X,.68);events=[];history=[]
        v=int(preview(f));history.append(('front',v))
        while True:
            a=choose(tuple(history))
            events.append(dict(action=a,time=float(self.d.time),observations=list(history)))
            if a in DIRECT:break
            assert a in ('side','probe') and a not in [k for k,_ in history]
            if ok and a=='side':
                ok=self.walk_xy(SIDE_X,SIDE_Y);current=(SIDE_X,SIDE_Y);where=current
                f=self.capture(*current,'farcam','side',out) if ok else [0]*5
                cue=int(preview(f)) if ok else -1
            elif ok:
                ok=self.walk_xy(B_X,0.) and self.walk(ANCHOR);current=(ANCHOR,0.)
                cue=self.probe()[0] if ok else -1
            else:cue=-1
            history.append((a,cue))
        fresh=None
        if ok and a=='wait':
            if current!=where:
                ok=self.walk_xy(*where)
            if ok:
                self.until(*where,self.release_time+1.5)
                fresh=self.capture(*where,'farcam','cargo',out) if not self.fail else None
            current=where
        if ok and current!=(B_X,0.):ok=self.walk_xy(B_X,0.)
        if ok and a=='descend':
            ok=self.transfer(False) and self.walk(A_X)
            if ok:
                self.until(A_X,0.,self.release_time+1.5)
                fresh=self.capture(A_X,0.,'nearcam','cargo',out) if not self.fail else None
                ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        self.mark('finish',bool(ok and not self.fail));self.audit_sources()
        y=decode(fresh) if fresh is not None else -1
        rs={r['kind']:r for r in self.receipts};q=rs['initial'];q2=rs.get('cargo')
        core=Reader(T)([first[0],first[4],first[2],first[3]])
        served=bool(ok and not self.fail and core==0 and q['turned'] and q['source_pixels'][2]>=20 and abs(q['rail']-1.68)<.10)
        src=bool(q2 and q2['turned'] and q2['source_pixels'][c['cargo']]>=20 and abs(q2['rail'])<.10)
        return dict(config=c,decisions=events,front=v,side=dict(history).get('side'),probe=dict(history).get('probe'),
            beam=self.beams,actual_gate=self.model.geom('gate_B_slab').id,obs=y,ok=served,source=src,time=float(self.d.time)-t,
            decision=t,completed=bool(ok and not self.fail),reason=self.reason,receipts=self.receipts,actions=self.events)

def boot():
    global sim
    sim=ProbeWindow()

def trial(params):
    split,i,g,c,d,pathlist=params
    for path in pathlist:
        file=HERE/(split+'_native')/f'{i:03d}_{g}_{c}_{d}'/'_'.join(path)/'episode.json'
        if file.exists():continue
        file.parent.mkdir(parents=True,exist_ok=True)
        row=sim.execute(config(split,i,g,c,d),lambda h:path[len(h)-1],file.parent)
        row['assigned_path']=list(path)
        np.savez_compressed(file.parent/'motion.npz',track=np.asarray(sim.track,np.float32),carriage=np.asarray(sim.cart_log,np.float32))
        temp=file.with_suffix('.tmp');temp.write_text(json.dumps(row,separators=(',',':'))+'\n');temp.replace(file)

def verify(file):
    j=json.loads(file.read_bytes())
    for k,h in j['hashes'].items():assert hashlib.sha256((HERE/k).read_bytes()).hexdigest()==h,k

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=START);p.add_argument('--workers',type=int,default=20)
    a=p.parse_args()
    if a.split!='dev':verify(HERE/'design_lock.json')
    if a.split=='test':verify(HERE/'test_lock.json')
    jobs=[(a.split,i,g,c,d,PATHS if a.split!='dev' else (('side','probe','descend'),('probe','side','wait'),('probe','descend'))) for i,g,c,d in product(range(COUNT[a.split]),(0,1),(0,1),(0,1))]
    with ProcessPoolExecutor(a.workers,initializer=boot) as ex:list(ex.map(trial,jobs))
