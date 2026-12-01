"""Issue one timing choice per hidden-clock dispatch. Score alternatives after the decisions are sealed."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from actors import Actor,Model,Receipt
from records import Bank,bill,dump,load,cells_for

ENVS=("old","new_fast_switch","new_midpoint")
OPERATING=("always_early","always_late","fixed_mean","last_receipt","myopic","bayes8","thompson_warm","thompson_cold")
REFERENCE=("informed_fit","informed_hindsight")
NREPS=128
STEPS=128
H0=1/32


def tasks(idx,nlayouts,env):
    rng=np.random.default_rng(np.random.SeedSequence([1864901201,idx,ENVS.index(env)]))
    lead=rng.integers(4,size=STEPS);layout=rng.integers(nlayouts,size=STEPS)
    wing=rng.integers(2,size=STEPS);cargo=rng.integers(2,size=STEPS)
    change=rng.random(STEPS)<(H0 if env=="old" else 1/8)
    if env=="new_midpoint":
        change[:]=False;change[64]=True
    change[0]=rng.integers(2)
    modes=np.logical_xor.accumulate(change).astype(int)
    # Explicit scalar recurrence, including initial state.
    check=np.cumsum(change,dtype=int)%2
    if not np.array_equal(check,modes):
        modes=check
    return lead,layout,wing,cargo,modes


def model_from(stats,hazard):
    return Model(bill(stats)[:,[0,-1]],stats[:,0,0,5],hazard)


class Grant:
    """Expose only the issued potential outcome; forbid a second read at the same dispatch."""
    def __init__(self,bank,series):
        self.source=bank;self.series=series;self.next=0

    def issue(self,i,action):
        assert i==self.next and action in (0,1)
        self.next+=1
        l,n,w,c,h=(a[i] for a in self.series)
        r=self.source.metrics[l,0 if h==0 else -1,action,n,w,c]
        return Receipt(float(bill(r)),bool(r[5]),bool(r[2]),bool(r[3]),bool(r[4]),float(r[7]))


def simulate(native,frozen,path):
    training=load(frozen);tr=np.array(training["metrics"])
    trace={}
    for env in ENVS:
        split="test" if env=="old" else "offgrid"
        bank=Bank(native,split)
        m=model_from(tr[cells_for(training["leads"],split=="offgrid")],H0)
        truth=model_from(bank.averages(),H0)
        modes=OPERATING+REFERENCE+(("hindsight_bayes",) if env=="old" else ())
        for mode in modes:
            actions=np.empty((NREPS,STEPS),dtype=np.uint8)
            receipts=np.empty((NREPS,STEPS,6))
            for rep in range(NREPS):
                series=tasks(rep,bank.layouts,env)
                broker=Grant(bank,series)
                actor=Actor(mode,truth if mode=="hindsight_bayes" else m,
                      np.random.default_rng(np.random.SeedSequence([1865001201,rep,ENVS.index(env)])))
                for i,lead in enumerate(series[0]):
                    if mode in REFERENCE:
                        costs=(m if mode=="informed_fit" else truth).c[lead,series[4][i]]
                        arm=int(costs[1]<costs[0]-1.e-9)
                    else:
                        arm=actor.choose(lead,STEPS-i)
                    receipt=broker.issue(i,arm)
                    actions[rep,i]=arm;receipts[rep,i]=receipt
                    if mode not in REFERENCE:actor.observe(lead,arm,receipt)
                assert broker.next==STEPS
            trace[env+"__"+mode+"__actions"]=actions
            trace[env+"__"+mode+"__receipt"]=receipts
        print(env,"sealed",flush=True)
    np.savez_compressed(path,**trace)


def interval(x):
    x=np.asarray(x)
    return (x.mean()+np.array([-1,1])*1.96*x.std(ddof=1)/np.sqrt(len(x))).tolist()


def score(native,trace,out):
    with np.load(trace,allow_pickle=False) as arc:
        evaluation={}
        for env in ENVS:
            bank=Bank(native,"test" if env=="old" else "offgrid")
            truecost=model_from(bank.averages(),H0).c
            modes=OPERATING+REFERENCE+(("hindsight_bayes",) if env=="old" else ())
            costs={};rows={}
            for mode in modes:
                arms=arc[env+"__"+mode+"__actions"]
                allf=[];regret=[];explore=[]
                signal=arc[env+"__"+mode+"__receipt"]
                for rep in range(NREPS):
                    lead,layout,wing,cargo,state=tasks(rep,bank.layouts,env)
                    action=arms[rep]
                    m=bank.metrics[lead,np.where(state==0,0,len(bank.lags)-1),action,layout,wing,cargo]
                    actual=bill(m);expected=truecost[lead,state,:]
                    f=np.column_stack([actual,m[:,:7],m[:,7]>=0,action==0])
                    assert np.allclose(signal[rep],np.column_stack([actual,m[:,5],m[:,2:5],m[:,7]]))
                    allf.append(f)
                    regret.append(expected[np.arange(STEPS),action]-expected.min(axis=1))
                    explore.append((action==1)&(expected[:,0]<expected[:,1]-1.e-9))
                f=np.stack(allf)
                labels=("loss","elapsed","reads","correct","open","unsupported","active","complete","timed_receipt","early")
                costs[mode]=f[:,:,0].mean(axis=1)
                rows[mode]=dict(means=dict(zip(labels,f.mean(axis=(0,1)).tolist())),
                      pseudo_regret=float(np.mean(regret)),blocks_loss=f[:,:,0].reshape(NREPS,4,32).mean(axis=(0,2)).tolist(),
                      late_when_informed_prefers_early=float(np.mean(explore)),
                      blocks_pseudo_regret=np.mean(np.reshape(regret,(NREPS,4,32)),axis=(0,2)).tolist())
            for mode in modes:
                gain=costs[mode]-costs["bayes8"]
                rows[mode]["paired_gain_from_bayes8"]=float(gain.mean())
                rows[mode]["paired_gain_mc_95"]=interval(gain)
            evaluation[env]=rows
    dump(out,dict(streams=NREPS,jobs_per_stream=STEPS,trace_sha256=sha256(trace.read_bytes()).hexdigest(),environments=evaluation))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["run","score"])
    p.add_argument("native",type=Path);p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();(simulate if a.stage=="run" else score)(a.native,a.input,a.output)
