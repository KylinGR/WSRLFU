"""Describe which previously purchased single-object evidence was available on deferred compound reports."""
from itertools import product
from pathlib import Path
from collections import Counter
import argparse,gzip,json
from planner import PAIRS,MODES,tier
def calculate(groups,rates):
 results={m:Counter() for m in MODES}
 for group in groups:
  for pair,mode in product(PAIRS,MODES):
   j=group['jobs']['/'.join(('+'.join(pair),mode,'specific'))];c=results[mode];c['assigned']+=1
   if j['proof'] is not None:continue
   c['compound_deferred']+=1;p=j['path'];rs=[group['paths'][p[:i]] for i in range(len(p)+1)]
   n=0;chosen=[]
   for label in pair:
    best=max(range(len(rs)),key=lambda i:rates[label]['rate'][tier(rs[i]['symbol'][label])])
    confidence=rates[label]['rate'][tier(rs[best]['symbol'][label])]
    if confidence>.5 and rs[best]['localized'][label]:n+=1;chosen.append(best)
   c['deferred_with_'+str(n)+'_grounded_individual_selected_boxes']+=1
   if n==2 and len(set(chosen))>1:c['two_individual_sightings_selected_from_different_exposures']+=1
 return {m:dict(c) for m,c in results.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('live',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 groups=[json.loads(f.read_bytes()) for f in sorted(a.live.glob('*/*.json'))]
 a.out.write_text(json.dumps(calculate(groups,json.loads(a.fit.read_bytes())['precision']),indent=2)+'\n')
