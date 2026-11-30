"""Optimistic full-tree visual ceilings. Uses all legal paths only after prospective live service."""
import argparse,itertools,json
from pathlib import Path
from collections import Counter
def run(trees):
    summary={};starts=0
    for path in sorted(trees.glob('*/*.json')):
        tree=json.loads(path.read_bytes());starts+=1
        for a,b in [('chair','sofa'),('chair','plant'),('chair','tv')]:
          for mode in ['separate','joint']:
            flags={k:False for k in ('reference','detector','compulsory_reference','compulsory_detector')}
            shortest={'reference':None,'detector':None}
            for route in tree['paths']:
                rows=[tree['paths'][route[:i]] for i in range(len(route)+1)]
                for i,r in enumerate(rows):
                    for j,s in enumerate(rows):
                        if mode=='joint' and i!=j:continue
                        complete=bool(r['source'].get(a) and s['source'].get(b))
                        actual=complete and r['localized'][a] and s['localized'][b] and r['symbol'][a]>=4 and s['symbol'][b]>=4
                        for h,present in [('reference',complete),('detector',actual)]:
                            flags[h]|=present
                            if present:
                                if not route:flags['compulsory_'+h]=True
                                if shortest[h] is None or len(route)<shortest[h]:shortest[h]=len(route)
            c=summary.setdefault(mode,Counter());c['assigned']+=1
            for k,v in flags.items():c[k]+=v
            for k,val in shortest.items():c[f'{k}_min_paid_{val}']+=1
    return dict(starts=starts,by_scope={k:dict(v) for k,v in summary.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('trees',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.trees),indent=2)+'\n')
