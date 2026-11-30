"""Independent checks of support certificates, probability intervals and affine regions."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'matched_station_move'
SIGNS=np.array([1,-1,-1,1])
P=.04884439808206955

def read(path):
    return json.loads(path.read_text())

def main():
    digest=(HERE/'protocol.sha256').read_text().split()[0]
    assert digest==hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()
    orig=read(SOURCE/'results.json')
    old_fit=read(SOURCE/'fit.json')
    rng=np.random.default_rng(1260400011)
    simulated=read(HERE/'symbolic_results.json')
    g=list(csv.DictReader((HERE/'symbolic_grid.csv').open()))
    assert len(g)==simulated['model_contract_conditions']==2700
    uniform=simulated['h']['uniform']
    assert uniform==simulated['h']['aligned']
    assert uniform=={'raw':[0,0],'verdict':[.75,.75],'triage':[.5,.5],'threshold':[.25,.25],'priority':[.5,0]}
    priority={}
    raw={}
    for r in g:
        key=tuple(r[k] for k in ('law','alpha_A','alpha_B','a_A','a_B','b_A','b_B','K','p'))
        if r['contract']=='priority':
            priority[key]=float(r['split_start_minus_pass'])
            a,b,K,p,alpha=[float(r[k]) for k in ('a_A','b_A','K','p','alpha_A')]
            assert abs(priority[key]-(a-p*alpha*(K+b)))<1e-11
        if r['contract']=='raw':
            raw[key]=float(r['split_start_minus_pass'])
    assert max(abs(v-raw[k]) for k,v in priority.items())<1e-11
    discrete_rates=0
    max_discrep=0.
    for split in ('fit','test'):
        d=read(HERE/('motor_'+split+'.json'))
        for row in d['settings']:
            rates=np.r_[np.linspace(0,1,1001), rng.uniform(0,1,100),P]
            cell=[]
            for z in row['action_cost_endpoints']:
                z=np.asarray(z)
                all_cost=z[:,:1]+(z[:,1:]-z[:,:1])*rates[None,:]
                cell.append(all_cost[2:].min(0)-all_cost[:2].min(0))
            vals=np.array(cell)
            four=np.all(SIGNS[:,None]*vals>1e-9,axis=0)
            intervals=row['strict_open_ranges']
            inds=np.array([any(a<r<b for a,b in intervals) for r in rates])
            assert np.all(four==inds)
            for a,b in row['simultaneous_open_ranges'] or []:
                assert any(u<=a<b<=v for u,v in intervals)
            for anchor in row['anchors']:
                p=anchor['p']
                for z,v,band in zip(row['action_cost_endpoints'],anchor['margins'],anchor['simultaneous_bands'] or [None]*4):
                    z=np.asarray(z)@np.array([1-p,p])
                    delta=z[2:].min()-z[:2].min()
                    max_discrep=max(max_discrep,abs(delta-v))
                    if band: assert band[0]-1e-10<=v<=band[1]+1e-10
            if (row['failure_penalty'],row['scan_fee'],row['lift_leg_fee'])==(120,0,0):
                base=orig['cells'] if split=='test' else old_fit['chosen']
                key='empirical_class_margin' if split=='test' else 'fit_optimal_class_margin'
                for (geom,contract),v in zip(d['cells'],cell):
                    max_discrep=max(max_discrep,abs(v[-1]-base[geom+'_'+contract][key]))
            discrete_rates+=len(rates)
    assert max_discrep<1e-9
    audit={'symbolic_scalar_checks':simulated['scalar_checks'],'symbolic_max_error':simulated['max_abs_error'],
           'priority_null_identity_checks':len(priority),'four_sign_continuous_regions_checked_at':discrete_rates,
           'motor_endpoint_and_original_primary_max_error':max_discrep,'protocol_sha256':digest}
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)

if __name__=='__main__':
    main()
