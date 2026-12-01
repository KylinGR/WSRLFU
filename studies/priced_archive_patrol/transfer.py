"""Carry intact learned complete policies (including signatures) into heldout native outcomes."""
import json
import numpy as np
from model import HERE,Planner,load,merge,write
from evaluate import index,assess
class Forced:
    def __init__(self,base,first):
        self.base=base;self.first=first
    def __getattr__(self,k):return getattr(self.base,k)
    def action(self,method,state):
        return self.first if state==self.base.root else self.base.dp(state)[1]
def actual_cost(row,fee):
    return row['time']+row['reads']*fee+90*row['omitted']+180*row['wrong']
def evaluate():
    data=json.loads((HERE/'envelope.json').read_bytes());bank=merge(load('fit'))
    track=index(load('test'),12);out={}
    for service,z in data.items():
        planes=z['planes'];actual_fee=8.;ends=[]
        for row in planes:
            mismatch,train_fee=row['anchor'];p=Forced(Planner(bank,service,train_fee,mismatch),row['a'])
            val=[]
            for shift in (0.,.5):
                rr=assess(p,'joint',track,12,shift)
                val.append([actual_cost(r,actual_fee) for r in rr['layout']])
            ends.append(val)
        ends=np.array(ends);mixture=np.zeros(len(planes))
        for p in z['minimax']['complete_policy_mix']:mixture[p['plane']]=p['weight']
        endmean=ends.mean(axis=2);mixend=mixture@endmean;best=endmean.min(axis=0)
        root_costs={}
        for d in (0,.15,.5):
            costs=endmean@np.array([1-2*d,2*d]);u=min(costs)
            root_costs[str(d)]={a:float(min(v for v,p in zip(costs,planes) if p['a']==a)) for a in sorted(set(p['a'] for p in planes))}
        out[service]={'mixture_endpoint_loss':list(mixend),'best_frozen_policy_endpoint_loss':list(best),
                      'endpoint_excess':list(mixend-best),'worst_over_continuous_interval':float((mixend-best).max()),
                      'fit_theoretical_regret':z['minimax']['worst_regret'],'number_of_frozen_policies':len(planes),
                      'heldout_frozen_first_action_values':root_costs,
                      'layout_mixture_endpoints':np.tensordot(mixture,ends,axes=(0,0)).tolist()}
    write(HERE/'transfer.json',out)
if __name__=='__main__':evaluate()
