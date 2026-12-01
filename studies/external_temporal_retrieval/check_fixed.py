"""Check every crossed cell using the independent NumPy mask decoder."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from prepare import orders
from score import decode_views


def check(work,gp,cp,reported):
    load=lambda p:json.loads(gzip.decompress(p.read_bytes()))
    graph=load(gp); captions=load(cp)
    truth=orders(work/'tasks.zip')
    expected=json.loads(reported.read_bytes())
    masks=set(); cells=0; workorders=0
    for name,plans in [('graph',graph),('caption',captions)]:
        observations,_,_,_,_=decode_views(work,plans)
        masks.update(observations)
        for r,data in plans.items():
            raw=expected['regimes'][r]
            modes=next(iter(data.values()))['arms']
            for m in modes:
                for w in ('dated','last_positive','backtrack'):
                    res=Counter()
                    for uid,t in data.items():
                        bag=t['current'];cls=t['query_class']
                        ans=truth[uid]['tasks'][0]['instance_name']
                        chosen=graph[r][uid]['arms'][w]['chosen']
                        frames=t['arms'][m]['frames']
                        visible=[observations[bag,f].get(cls,set()) for f in frames]
                        emitted=bool(chosen) and any(chosen in ns for ns in visible)
                        res.update(correct=emitted and chosen==ans,wrong=emitted and chosen!=ans,
                                   open=not emitted,target_observed=any(ans in ns for ns in visible),
                                   paid_views=len(frames),work_orders=1)
                        workorders+=1
                    assert dict(res)==raw[f'{name}/{m}'][w]
                    cells+=1
    assert expected['distinct_masks']==len(masks)
    return dict(all_crossover_cells=cells,order_policy_assignments=workorders,raw_camera_mask_pairs=len(masks),
                result_sha256=hashlib.sha256(reported.read_bytes()).hexdigest())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ('work','graph','caption','results','out'):ap.add_argument(field,type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(check(a.work,a.graph,a.caption,a.results),indent=2,sort_keys=True)+'\n')
