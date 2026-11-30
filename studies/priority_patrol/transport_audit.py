"""Check shaft interlocks, actual motion, supports and equal prefixes in all paid physical branches."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def audit(folder):
    totals=Counter()
    min_load=float('inf')
    largest_z_error=0.
    largest_open=0.
    minimum_loaded_fraction=1.
    for path in sorted(folder.glob('layout_*.json')):
        doc=json.loads(path.read_text())
        names=list(doc['trace_fields'])
        h=doc['config']['height']
        with np.load(path.with_suffix('.npz')) as native:
            for route,row in doc['rows'].items():
                samples=native[route]
                t=samples[:,names.index('time')]
                for idx,event in enumerate(row['events']):
                    name=event['event']
                    if not name.startswith('transport_'):
                        continue
                    _,start,end=name.split('_')
                    source,dest=int(start)-1,int(end)-1
                    totals['started_legs']+=1
                    totals[f'legs_{start}_{end}']+=1
                    assert abs(event['lift']-source*h)<.03
                    assert max(abs(x) for x in event['doors'])<=.025
                    after=row['events'][idx+1]
                    if after['event']!=f'arrive_{end}':
                        totals['interrupted_legs']+=1
                        continue
                    totals['completed_legs']+=1
                    assert abs(after['lift']-dest*h)<.03
                    move=samples[(t>=event['time']-.00001)&(t<=after['time']+.00001)]
                    assert len(move)>9
                    max_open=np.max(np.abs(move[:,names.index('door_L1'):names.index('door_L3')+1]))
                    largest_open=max(largest_open,float(max_open))
                    assert max_open<.027
                    correction=abs((after['pose'][2]-event['pose'][2])-(after['lift']-event['lift']))
                    largest_z_error=max(largest_z_error,float(correction))
                    avg=float(move[:,names.index('load_N')].mean())
                    min_load=min(min_load,avg)
                    loaded=move[:,names.index('support_feet')]>0
                    minimum_loaded_fraction=min(minimum_loaded_fraction,float(loaded.mean()))
                    totals['sampled_transport_points']+=len(move)
                    totals['points_with_foot_contact']+=int(loaded.sum())
                    totals['legs_with_positive_mean_load']+=int(avg>0)
            for dr in ('up','down'):
                rows=doc['rows']
                p,r=rows[dr+'_pass'],rows[dr+'_return']
                dp=next(j for j,e in enumerate(p['events']) if e['event']=='dispatch')
                assert p['events'][:dp+1]==r['events'][:dp+1]
                when=p['events'][dp]['time']
                arrays=[native[dr+'_'+key] for key in ('pass','return')]
                prefix=[a[a[:,0]<when-1e-4] for a in arrays]
                np.testing.assert_array_equal(*prefix)
                totals['paired_prefixes']+=1;totals['matched_pre_dispatch_samples']+=len(prefix[0])
    out=dict(counts=dict(totals),largest_abs_closed_gate_during_motion_m=largest_open,
             largest_body_minus_lift_displacement_error_m=largest_z_error,minimum_leg_mean_foot_normal_load_N=min_load,
             minimum_leg_fraction_positive_foot_contact=minimum_loaded_fraction)
    return out

if __name__=='__main__':
    result=audit(HERE/'test_raw')
    (HERE/'transport_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
