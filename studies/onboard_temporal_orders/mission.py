"""The dispatcher's two symmetric two-time predicates; the physical apparatus is inherited without change."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'onboard_visual_patrol_pilot'
sys.path.insert(0,str(OLD))
from atrium import Atrium
from fitted import Reader

def signed_answer(old,current,target):
    if old==target or current==target:return 1
    return 0 if old==1-target and current==1-target else -1
def enumerate_answer(old,current,target):
    values={int(a==target or b==target) for a,b in product((0,1),repeat=2) if (old<0 or a==old) and (current<0 or b==current)}
    return next(iter(values)) if len(values)==1 else -1
def merge(a,b):
    if a<0:return b
    if b<0:return a
    return a if a==b else -1

class Order:
    def __init__(self,policy,target,threshold):
        self.name=policy;self.target=target;self.read=Reader(threshold)
    def __call__(self,initial,balcony):
        first,now=self.read(initial),self.read(balcony)
        solver=enumerate_answer if self.name=='four_worlds' else signed_answer
        answer=solver(first,now,self.target)
        if self.name=='four_worlds':
            descend=answer<0 and now<0 and any(solver(first,b,self.target)>=0 for b in (0,1))
        elif self.name=='selective':descend=answer<0 and now<0
        elif self.name=='resolve_current':descend=now<0
        elif self.name=='always':descend=True
        elif self.name=='pass':descend=False
        else:raise ValueError(self.name)
        return descend,answer
    def after(self,initial,balcony,near):
        first=self.read(initial);now=merge(self.read(balcony),self.read(near))
        fn=enumerate_answer if self.name=='four_worlds' else signed_answer
        return fn(first,now,self.target)

class Recorded(Atrium):
    def reset(self,c):
        self.active=False;self.lo=None;self.hi=None;self.n=0
        return super().reset(c)
    def mark(self,name,success=None):
        super().mark(name,success)
        if name=='RGB_balcony':
            self.active=True;self.lo=self.hi=float(self.d.qpos[self.rail]);self.n=1
    def step(self,cmd):
        super().step(cmd)
        if self.active:
            val=float(self.d.qpos[self.rail]);self.lo=min(self.lo,val);self.hi=max(self.hi,val);self.n+=1

def config(i,w):
    base=1492900001;gen=np.random.default_rng(base+i);state=('blocked','open','edge_inner','edge_outer')[i%4]
    loc={'blocked':2.57,'open':4.33,'edge_inner':2.87,'edge_outer':3.00}[state]
    jitter={'blocked':.04,'open':.18,'edge_inner':.12,'edge_outer':.12}[state]
    return dict(i=i,seed=base+i,world=w,old=w//2,new=w%2,stratum=state,shelf_x=float(loc+gen.uniform(-jitter,jitter)),
                height=(2.4,2.7,3.)[(i//4)%3],light=float(gen.uniform(.20,.97)),mu=float(gen.uniform(.73,.92)),offset=float(gen.uniform(-.025,.025)),yaw=float(gen.uniform(-.033,.033)))
