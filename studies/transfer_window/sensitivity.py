"""Descriptive utility sensitivity using all retained tag branches and completed/failed motor times."""
from pathlib import Path
import json
import numpy as np
from analyze import HERE,load
from logic import ACTIONS,state,initial_supported
def loss_at(r,price):
    out=state(r)
    penalty=0 if out=='supported' and initial_supported(r) else 2*price if out in ('wrong','true_unsupported') else price
    return r['elapsed']+penalty
def main():
    d=load('test');res={}
    for price in (15,30,60,90,120,180):
        weights=[];sc=[]
        for lead in (5.,26.):
            groups={k:[loss_at(d[i,lead,b,k],price) for i in range(80) for b in (0,1)] for k in (*ACTIONS,'certificate','bayes')}
            means={k:float(np.mean(v)) for k,v in groups.items()}
            best=min(ACTIONS,key=lambda k:(means[k],ACTIONS.index(k)))
            sc.append(dict(lead=lead,hindsight_fixed=best,means=means));weights.append(means[best]-means['certificate'])
        res[str(price)]=dict(saving_against_schedule_reoptimized_fixed=float(np.mean(weights)),by_schedule=sc)
    (HERE/'price_sensitivity.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
