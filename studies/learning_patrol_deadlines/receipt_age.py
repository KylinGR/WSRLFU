"""Vary only the switch rate of tomorrow's service and price memory of an actual paid receipt."""
from pathlib import Path
import argparse
import numpy as np

from records import Bank,dump,load
from online import model_from

HAZARDS=(0,1/256,1/128,1/64,1/32,1/16,1/8,1/4,1/2)
HORIZONS=(1,8,32,128)


def values(model,horizon=128):
    # state (last observed mode, number of transitions since) has exact posterior.
    h=model.hazard
    ages=np.arange(1,horizon+2)
    probs=.5+np.r_[0.,-.5*(1-2*h)**ages,+.5*(1-2*h)**ages]
    nexts=np.r_[0,np.minimum(np.arange(2,horizon+3),horizon+1),np.minimum(np.arange(horizon+3,2*horizon+4),2*horizon+2)]
    assert nexts.size==probs.size
    short,long=1,horizon+2
    weights=np.stack([1-probs,probs],axis=1)
    cost=np.einsum("sh,lha->sla",weights,model.c)
    v=np.zeros(len(probs))
    result={}
    for steps in range(1,horizon+1):
        none=v[nexts][:,None]
        after=(weights[:,0]*v[short]+weights[:,1]*v[long])[:,None]
        early=cost[:,:,0]+none
        late=cost[:,:,1]+after*model.active+(1-model.active)*none
        v=np.minimum(early,late).mean(axis=1)
        if steps in HORIZONS:result[steps]=float(v[0]/steps)
    return result


def run(native,out):
    data={}
    for bank in ("test","offgrid"):
        stats=Bank(native,bank).averages();model=model_from(stats,.5)
        g=model.c[:,:,1]-model.c[:,:,0]
        crossing={}
        for i,(a,b) in enumerate(g):
            if a*b<0:
                t=float(-a/(b-a));crossing[str(i)]=t
        hcrit=max((min(p,1-p) for p in crossing.values()),default=0.)
        prior=float(model.c.mean(axis=1).min(axis=1).mean())
        revealed=float(model.c.min(axis=2).mean())
        rows={}
        for h in HAZARDS:
            hist=values(model_from(stats,h))
            # Endpoint signs are enough for an affine per-lead action advantage.
            lower=(1-h)*g[:,0]+h*g[:,1]; upper=h*g[:,0]+(1-h)*g[:,1]
            unanimous=bool(np.all(lower*upper>=-1e-10))
            assert unanimous==(h>=hcrit-1.e-12)
            d={str(n):prior-v for n,v in hist.items()}
            if unanimous:assert max(abs(v) for v in d.values())<1.e-10
            assert abs(d["1"])<1.e-12 and min(d.values())>=-1e-9
            rows[str(h)]=dict(certificate=unanimous,value_by_horizon=d,informed_minus_no_memory_savings=prior-revealed)
        data[bank]=dict(cutoff_for_common_action=hcrit,strict_gain_crossings_by_lead_index=crossing,
                        no_memory_value=prior,model_revealed_value=revealed,prices=rows)
    dump(out,data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("native",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.native,a.out)
