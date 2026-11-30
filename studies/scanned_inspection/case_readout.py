"""Describe the first lexicographic source-separation case and the first live two-direction case."""
from pathlib import Path
import argparse,json,numpy as np
from planner import PAIRS,READ,METRE
def inspect(trees,live):
    res={'source_separate_only':None,'live_different_first_directions':None,'live_both_supported_after_different_first_directions':None}
    for f in sorted(trees.glob('*/*.json')):
        t=json.loads(f.read_bytes());rows=t['paths'];l=json.loads((live/t['scene']/f.name).read_bytes())
        for a,b in PAIRS:
            base=dict(scene=t['scene'],seed=t['seed'],categories=[a,b]);jobs={m:l['jobs'][f'{a}+{b}/{m}/specific'] for m in ('separate','joint')}
            actual={m:{k:j[k] for k in ('path','proof','metres','supported','unsupported')} for m,j in jobs.items()}
            if not res['source_separate_only']:
                best=None;joint=False
                for path in sorted(rows):
                    hist=[rows[path[:i]] for i in range(len(path)+1)]
                    first=[i for i,r in enumerate(hist) if r['source'].get(a)];second=[i for i,r in enumerate(hist) if r['source'].get(b)]
                    if set(first)&set(second):joint=True
                    if first and second:
                        dist=sum(r['travel'] for r in hist[1:]);candidate=(READ*len(path)+METRE*dist,path,first[0],second[0],dist)
                        if best is None or candidate<best:best=candidate
                if best and not joint:
                    cost,p,i,j,dist=best;res['source_separate_only']={**base,'reference_lowest_price_path':p,'reference_price':cost,'metres':dist,'per_class_cited_prefixes':[p[:i],p[:j]],'actual':actual}
            pa,pb=[j['path'] for j in jobs.values()]
            if pa and pb and pa[0]!=pb[0]:
                delta=float(np.linalg.norm(np.array(rows[pa[0]]['pose'][:3])-rows[pb[0]]['pose'][:3]))
                if delta>.10:
                    v={**base,'first_physical_separation_metres':delta,'actual':actual}
                    if res['live_different_first_directions'] is None:res['live_different_first_directions']=v
                    if all(j['supported'] for j in jobs.values()) and res['live_both_supported_after_different_first_directions'] is None:res['live_both_supported_after_different_first_directions']=v
    return res
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('trees',type=Path);p.add_argument('live',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(inspect(a.trees,a.live),indent=2)+'\n')
