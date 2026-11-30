"""Hold the observable maintenance signal and terrain fixed, flip only the hidden maintenance outcome."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import collect

H=Path(__file__).resolve().parent

def one(i):
    c=collect.design('test',i); old=json.loads((H/'test_raw'/f'layout_{i:03}.json').read_bytes())
    n=dict(c,command=c['command']^c['touch'])
    rows={}; summaries={}
    for policy in ('return','selective'):
        r,trace=collect.robot.mission(n,policy,c['active_query']);base=old['rows'][policy]
        name='return' if policy=='return' else policy
        d0=next(e for e in r['events'] if e['event']=='dispatch')
        d1=next(e for e in base['events'] if e['event']=='dispatch')
        original=np.load(H/'test_raw'/f'layout_{i:03}.npz')[name]
        # Match observed robot/platform trajectory. The four private external
        # fixture columns intentionally differ behind the ground-floor wall.
        before=trace[trace[:,0]<=d0['time']+1e-6,:22]
        other=original[original[:,0]<=d1['time']+1e-6,:22]
        agree=(r['old']==base['old'] and r['flags']==base['flags'] and d0==d1 and
               r['returning']==base['returning'] and np.array_equal(before,other))
        paid=[]
        if r['fresh'] and base['fresh']:
            for j,(a,b) in enumerate(zip(r['fresh'][0]['bits'],base['fresh'][0]['bits'])):
                if a!=-1 and b!=-1: paid.append(dict(channel=j,expected_flip=bool(c['touch']&(1<<j)),changed=a!=b))
        rows[policy]=r
        summaries[policy]=dict(same_visible_history_action_and_pose=agree,prefix_samples=len(before),paid=paid,service=r['service'])
    collect.dump(H/'counterfactual_raw'/f'layout_{i:03}.json',dict(original=c,intervened=n,rows=rows))
    return summaries

if __name__=='__main__':
    collect.check()
    (H/'counterfactual_raw').mkdir(exist_ok=True)
    ixs=[i for i in range(128) if collect.design('test',i)['touch']][:16]
    with ProcessPoolExecutor(12,initializer=collect.boot) as pool:
        data=dict(zip(ixs,pool.map(one,ixs)))
    rows=[v for job in data.values() for v in job.values()]; paid=[ch for r in rows for ch in r['paid']]
    out=dict(layouts=ixs,missions=len(rows),identical_dispatches=sum(v['same_visible_history_action_and_pose'] for v in rows),
             serviced=sum(r['service'] for r in rows),paid_channel_pairs=len(paid),changed=sum(p['changed'] for p in paid),
             mismatch_expected=sum(p['changed']!=p['expected_flip'] for p in paid),records=data)
    (H/'counterfactual.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='records'})
