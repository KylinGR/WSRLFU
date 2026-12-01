"""Compare the separately integrated current-first and work-order-first quadruped policies."""
from collections import Counter,defaultdict
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from evaluate import status

def load(path):return json.loads(path.read_bytes())
def summarize(ref,control,cases):
    reg={(r['layout'],r['old']) for r in load(cases)['pairs'] if r['mode']=='normal' and r['across_orders_pixels'] and all(v['pixel_time_pose'] for v in r['same_by_work_order'].values())}
    assert len(reg)==18
    results=defaultdict(Counter);rows=[]
    for idx in range(24):
        label=f'{idx:03d}'
        for w in range(4):
            for target in range(2):
                files=[p/label/f'w{w}'/f't{target}'/'mission.json' for p in (ref/'normal',control)]
                r0,r1=map(load,files)
                assert r0['config']==r1['config'] and r0['target']==r1['target']==target
                equal=([v['sha'] for v in r0['reads'][:2]]==[v['sha'] for v in r1['reads'][:2]])
                raw=[]
                for tag,r,p in zip(('query','current'),(r0,r1),files):
                    for obs in r['reads']:
                        if obs['turned']:
                            rgb=np.array(Image.open(p.parent/(obs['kind']+'.png')).convert('RGB'))
                            assert hashlib.sha256(rgb.tobytes()).hexdigest()==obs['sha']
                    outcome=status(r,'source_votes')
                    if tag=='current':assert r['verified_outcome']==outcome
                    c=Counter(dict(n=1,supported=int(outcome=='supported'),returns=int(r['returned']),
                                   unresolved=int(r['declared']<0),seconds=float(r['elapsed']),reads=sum(q['turned'] for q in r['reads']),
                                   exact_policy_prefix=int(equal)))
                    results[f'all/{tag}'].update(c)
                    if (label,w//2) in reg:
                        results[f'alias/{tag}'].update(c)
                        use='stable' if w//2==target else 'sensitive';results[f'alias/{use}/{tag}'].update(c)
                    raw.append(dict(policy=tag,**c))
                rows.append(dict(layout=idx,world=w,target=target,alias=(label,w//2) in reg,policy_pair=raw))
    return dict(groups=results,missions=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('reference','current','cases','out'):p.add_argument(k,type=Path)
    a=p.parse_args();x=summarize(a.reference,a.current,a.cases);a.out.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
