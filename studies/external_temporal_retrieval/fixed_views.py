"""Post hoc crossed schedules and signers. Complete three-frame receipts for all actors."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path

from PIL import Image

from prepare import orders
from score import names_for

WRITERS=('dated','last_positive','backtrack')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def audit(work,graph,captions):
    jobs=orders(work/'tasks.zip')
    by_bag={}
    seen={}
    totals={}
    def readout(bag,f,klass):
        if bag not in by_bag:
            folder=work/'extracted'/'starbench_data'/bag/'0'
            colors=json.loads((folder/'instance_colors.json').read_bytes())
            by_bag[bag]={r['frame_idx']:[(n['class_name'],n['prefab_name'],tuple(round(255*v) for v in colors[str(n['id'])])) for n in r['frame_nodes']] for r in json.loads((folder/'gt_annotations.json').read_bytes())}
        key=(bag,f)
        if key not in seen:
            with Image.open(work/'extracted'/names_for(bag,f)[1]) as im:
                im=im.convert('RGB')
                pixels={rgb:n for n,rgb in im.getcolors(im.width*im.height)}
            seen[key]={(c,n) for c,n,rgb in by_bag[bag].get(f,[]) if n and pixels.get(rgb,0)>=20}
        return {n for c,n in seen[key] if c==klass}
    for r,gg in graph.items():
        total=defaultdict(lambda:defaultdict(Counter))
        for uid,t in gg.items():
            q=jobs[uid]['tasks'][0]
            target=q['instance_name']; bag=t['current']; klass=t['query_class']
            for instrument,trial in [('graph',t),('caption',captions[r][uid])]:
                for mode,arm in trial['arms'].items():
                    key=f'{instrument}/{mode}'
                    frames=arm['frames']
                    assert len(frames)==len(set(frames))==3
                    candidates=set().union(*(readout(bag,f,klass) for f in frames))
                    for writer in WRITERS:
                        name=t['arms'][writer]['chosen']
                        signed=name if name in candidates else None
                        c=total[key][writer]
                        c['work_orders']+=1;c['paid_views']+=len(frames)
                        c['target_observed']+=target in candidates
                        c['correct']+=signed==target
                        c['wrong']+=signed is not None and signed!=target
                        c['open']+=signed is None
        totals[r]=total
    return dict(distinct_masks=len(seen),regimes=totals)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ('work','graph','captions','out'):ap.add_argument(field,type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(audit(a.work,read(a.graph),read(a.captions)),sort_keys=True,indent=2)+'\n')
