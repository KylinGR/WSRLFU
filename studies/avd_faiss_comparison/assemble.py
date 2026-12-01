"""Assemble deterministic policy results separately from host-specific setup costs."""
import argparse
import json
from pathlib import Path
from timing import CASES

def load(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def aggregate(work,result,setup):
    policies={};training={};costs={}
    for family,param in CASES:
        nm=family+str(param);policies[nm]=load(work/f'policy-{nm}.json')
        co=load(work/f'setup-{nm}.json')
        if family=='pq':
            d=load(work/f'train-{param}.json')
            co.update({k:d.pop(k) for k in ('affinity','fit_wall_seconds','train_threads')})
            training[nm]=d
        costs[nm]=co
    write(result,dict(full_and_compressed=policies,training=training,selected_training_rows=12288,
        source_candidate_training_rows=343909,ranking='sha256 of training-home RPN file name',calibrated_on_test=False))
    aff=[set(costs['pq'+str(m)]['affinity']) for m in (64,512,1024,2048)]
    disjoint=all(len(x)==2 for x in aff) and len(set.union(*aff))==8
    write(setup,dict(disjoint_two_core_fit_affinities=disjoint,concurrent_gallery_setups=True,offline_costs=costs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('work','result','setup'):p.add_argument(n,type=Path)
    a=p.parse_args();aggregate(a.work,a.result,a.setup)
