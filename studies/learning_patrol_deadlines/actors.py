"""Controllers see public lead, their own receipt and the bill for the action they selected."""
from functools import lru_cache
from typing import NamedTuple
import math
import numpy as np

EARLY,LATE=0,1


class Receipt(NamedTuple):
    bill:float
    active:bool
    correct:bool
    open:bool
    unsupported:bool
    late_seconds:float


def advance(state):
    return state+(1 if state>0 else -1 if state<0 else 0)


def update_state(state,receipt):
    if receipt.late_seconds>=0:
        return 1 if receipt.late_seconds>8 else -1
    return advance(state)


def slow_probability(state,hazard):
    if not state:return .5
    return .5 + math.copysign(.5,state)*(1-2*hazard)**abs(state)


class Model:
    def __init__(self,cost,activation,hazard):
        self.c=np.asarray(cost)       # [lead, true service state, timing action]
        self.active=np.asarray(activation)
        self.hazard=hazard

    def conditional(self,lead,p):
        return (1-p)*self.c[lead,0]+p*self.c[lead,1]

    @lru_cache(None)
    def actions(self,lead,state,horizon):
        p=slow_probability(state,self.hazard)
        q=self.conditional(lead,p)
        if horizon==1:
            return tuple(q)
        missing=self.future(advance(state),horizon-1)
        known=(1-p)*self.future(-1,horizon-1)+p*self.future(1,horizon-1)
        return (q[EARLY]+missing,q[LATE]+self.active[lead]*known+(1-self.active[lead])*missing)

    @lru_cache(None)
    def future(self,state,horizon):
        return sum(min(self.actions(i,state,horizon)) for i in range(len(self.active)))/len(self.active)


class Actor:
    def __init__(self,mode,model,rng):
        self.mode=mode;self.m=model;self.state=0;self.rng=rng
        self.mean=np.zeros((len(model.active),2,2))
        self.cov=np.tile((30.**2*np.eye(2))[None,None,:,:],(len(model.active),2,1,1))

    def choose(self,lead,remaining):
        p=slow_probability(self.state,self.m.hazard)
        if self.mode=="always_early":return EARLY
        if self.mode=="always_late":return LATE
        if self.mode=="fixed_mean":
            values=self.m.conditional(lead,.5)
        elif self.mode=="last_receipt":
            values=self.m.conditional(lead,float(self.state>0) if self.state else .5)
        elif self.mode.startswith("thompson"):
            self.feature=np.array([1.,2*p-1])
            self.pred=self.m.conditional(lead,p) if self.mode=="thompson_warm" else np.zeros(2)
            variance=np.einsum("i,aij,j->a",self.feature,self.cov[lead],self.feature)
            values=self.pred+self.mean[lead]@self.feature+np.sqrt(np.maximum(0,variance))*self.rng.standard_normal(2)
        else:
            horizon={"myopic":1,"bayes8":8,"hindsight_bayes":remaining}[self.mode]
            values=self.m.actions(lead,self.state,min(horizon,remaining))
        return int(values[1]<values[0]-1.e-9)

    def observe(self,lead,action,receipt):
        if self.mode.startswith("thompson"):
            m=self.mean[lead,action];cov=self.cov[lead,action]
            cv=cov@self.feature
            weight=cv/(45.**2+self.feature@cv)
            m+=weight*(receipt.bill-self.pred[action]-self.feature@m)
            cov-=np.outer(weight,cv)
        self.state=update_state(self.state,receipt)
