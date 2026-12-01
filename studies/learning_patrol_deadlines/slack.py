"""An activation-aware physical slack prior and posterior update from observed service times."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from actors import Actor,Model,update_state,slow_probability
from records import Bank,bill,load,dump
from online import ENVS,NREPS,STEPS,H0,Grant,tasks,interval,model_from


class Transfer:
    def __init__(self,training,leads):
        src=load(training)
        vals=np.array(src["metrics"]);self.src=np.array(src["leads"])
        self.leads=np.array(leads)
        gain=bill(vals)[:,:,1]-bill(vals)[:,:,0]
        active=vals[:,:,1,5]
        self.active=float(active.mean()); self.early=bill(vals)[:,0,0]
        x=np.subtract.outer(self.src,src["lags"]).ravel()
        y=(gain-active*np.array(src["lags"])+(1-active)*8.).ravel()
        self.locations=np.unique(x)
        self.residual=[float(y[x==z].mean()) for z in self.locations]

    @lru_cache(None)
    def predict(self,short,long,hazard):
        com=self.early[np.abs(self.leads[:,None]-self.src).argmin(axis=1)]
        delays=np.array([short,long])
        gain=np.interp(self.leads[:,None]-delays,self.locations,self.residual)+(self.active*delays)-(1-self.active)*8.
        shape=np.empty((len(self.leads),2,2))
        shape[:,:,0]=com[:,None];shape[:,:,1]=com[:,None]+gain
        return Model(shape,np.full(len(self.leads),self.active),hazard)


class Calibrated:
    def __init__(self,name,transfer):
        self.name=name;self.fit=transfer;self.state=0;self.times=[4.,12.]
        self.m=self.fit.predict(*self.times,H0)

    def choose(self,l,left):
        if self.name=="slack_fixed":
            v=self.m.conditional(l,.5)
        else:
            v=self.m.actions(l,self.state,min(8 if "eight" in self.name else 1,left))
        return int(v[1]<v[0]-1e-9)

    def observe(self,r):
        self.state=update_state(self.state,r)
        if "measure" in self.name and r.late_seconds>=0:
            self.times[int(r.late_seconds>8)]=round(r.late_seconds,3)
            self.m=self.fit.predict(*self.times,H0)


def run(native,training,output):
    source=load(training);threshold=source["policies"]["8/90/180"]["cut"]
    all_results={}
    for env in ENVS:
        bank=Bank(native,"test" if env=="old" else "offgrid")
        hz=H0 if env=="old" else 1/8
        truth=model_from(bank.averages(),hz);fit=Transfer(training,bank.leads)
        methods=("slack_fixed","slack_one","slack_eight","slack_one_measure","slack_eight_measure","posted_original_cut")
        if env!="new_midpoint":methods+=("truth_eight","truth_full")
        rows={}
        all_cost={}
        for name in methods:
            per=np.zeros((NREPS,STEPS,7));changes=0
            for rep in range(NREPS):
                stream=tasks(rep,bank.layouts,env);grant=Grant(bank,stream);agent=Calibrated(name,fit)
                for i,lead in enumerate(stream[0]):
                    state=stream[4][i];real_delay=bank.lags[-1] if state else bank.lags[0]
                    if name=="posted_original_cut":arm=int(bank.leads[lead]-real_delay>threshold)
                    elif name.startswith("truth"):
                        v=truth.actions(lead,agent.state,min(8,STEPS-i) if name=="truth_eight" else STEPS-i)
                        arm=int(v[1]<v[0]-1e-9)
                    else:arm=agent.choose(lead,STEPS-i)
                    rec=grant.issue(i,arm);before=agent.times.copy();agent.observe(rec)
                    changes+=int(before!=agent.times)
                    c=truth.c[lead,state]
                    per[rep,i]=[rec.bill,c[arm]-c.min(),rec.late_seconds>=0,rec.correct,rec.open,rec.unsupported,arm==0]
                assert grant.next==STEPS
            keys=("loss","pseudo_regret","timed_receipt","correct","open","unsupported","early")
            rows[name]=dict(means=dict(zip(keys,per.mean(axis=(0,1)).tolist())),duration_updates=changes,
                blocks_loss=per[:,:,0].reshape(NREPS,4,32).mean(axis=(0,2)).tolist())
            all_cost[name]=per[:,:,0].mean(axis=1)
        for name,v in rows.items():
            diff=all_cost[name]-all_cost["slack_eight_measure"]
            v["gain_from_eight_measure"]=float(diff.mean());v["paired_mc_95"]=interval(diff)
        all_results[env]=rows
    dump(output,dict(training_sha256=sha256(training.read_bytes()).hexdigest(),environments=all_results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("training",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.native,a.training,a.out)
