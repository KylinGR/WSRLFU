"""Independently distinguish existence across incompatible branches, one route, and one exposure."""
from collections import Counter
from pathlib import Path
from itertools import product
import argparse,gzip,json
from planner import NODES,PAIRS
CLASSES=('chair','plant','sofa','tv')
def native(folder):
    for f in sorted(folder.glob('*/*.json')):
        t=json.loads(f.read_bytes())
        yield t['scene'],t['seed'],{p:({c for c in CLASSES if row['source'].get(c)},{c for c in CLASSES if row['localized'][c] and row['symbol'][c]>=4}) for p,row in t['paths'].items()}
def anonymous(path):
    for scene,seed,entries,_,_ in json.loads(gzip.decompress(path.read_bytes())):
        views={}
        for p,(sym,src,loc,_,_) in zip(NODES,entries):
            views[p]=({c for c,b in zip(CLASSES,src) if b},{c for c,b in zip(CLASSES,loc) if b and sym[c]>=4})
        yield scene,seed,views
def run(groups):
    rows={key:Counter() for key in ('reference','localized_detector')};examples={};scene_stats={}
    for scene,seed,views in groups:
        for index,standard in enumerate(('reference','localized_detector')):
            for a,b in PAIRS:
                A=sorted(p for p,v in views.items() if a in v[index]);B=sorted(p for p,v in views.items() if b in v[index])
                pooled=bool(A and B);together=bool(set(A)&set(B));reachable=any(u.startswith(v) or v.startswith(u) for u,v in product(A,B))
                independent=[]
                for p in NODES:
                    bits=set()
                    for i in range(len(p)+1):bits.update(views[p[:i]][index])
                    if {a,b}<=bits:independent.append(p)
                assert bool(independent)==reachable and (not together or reachable) and (not reachable or pooled)
                c=rows[standard];cs=scene_stats.setdefault(scene,{}).setdefault(standard,Counter())
                for x in (c,cs):
                    x['assigned_pairs']+=1;x['marginal_pool']+=pooled;x['single_route']+=reachable;x['single_photo']+=together
                    x['lost_at_route_compatibility']+=pooled and not reachable;x['lost_at_single_source_requirement']+=reachable and not together
                if pooled and not reachable and standard not in examples:
                    u,v=min(product(A,B),key=lambda x:(len(x[0])+len(x[1]),x))
                    examples[standard]=dict(scene=scene,seed=seed,targets=[a,b],marginal_class_prefixes=[u,v])
    return {'all':{k:dict(c) for k,c in rows.items()},'per_scene':{s:{k:dict(v) for k,v in std.items()} for s,std in scene_stats.items()},'first_incompatible_branch_examples':examples}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--anonymous',action='store_true');a=p.parse_args();res=run(anonymous(a.source) if a.anonymous else native(a.source));a.output.write_text(json.dumps(res,indent=2)+'\n')
