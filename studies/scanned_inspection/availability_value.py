"""Price the reproducible optimistic service improvement from acquiring additional snapshots of the same scene."""
from pathlib import Path
from itertools import product
from collections import Counter
import argparse,json
from planner import PAIRS,MODES,READ,METRE,tier

def opportunity(folder,fit):
    rates=json.loads(fit.read_bytes())['precision']
    counts={mode:{standard:Counter() for standard in ('source','qualified_localization','frozen_reader')} for mode in MODES}
    for file in sorted(folder.glob('*/*.json')):
        paths=json.loads(file.read_bytes())['paths']
        for pair,mode in product(PAIRS,MODES):
            a,b=pair;best={s:(0.,0) for s in counts[mode]};origin={s:False for s in best}
            for path in sorted(paths,key=lambda p:(len(p),p)):
                rs=[paths[path[:i]] for i in range(len(path)+1)]
                price=READ*len(path)+METRE*sum(r['travel'] for r in rs[1:])
                candidates=[(i,j) for i in range(len(rs)) for j in range(len(rs)) if mode=='separate' or i==j]
                def prob(ij):
                    i,j=ij
                    return rates[a]['rate'][tier(rs[i]['symbol'][a])]*rates[b]['rate'][tier(rs[j]['symbol'][b])]
                i,j=max(candidates,key=prob)
                available={
                    'source':any(rs[x]['source'].get(a) and rs[y]['source'].get(b) for x,y in candidates),
                    'qualified_localization':any(rs[x]['symbol'][a]>=4 and rs[x]['localized'][a] and rs[y]['symbol'][b]>=4 and rs[y]['localized'][b] for x,y in candidates),
                    'frozen_reader':prob((i,j))>.5 and rs[i]['localized'][a] and rs[j]['localized'][b]}
                for standard,ok in available.items():
                    if not path:origin[standard]=bool(ok)
                    if ok and 1-price>best[standard][0]:
                        best[standard]=(1-price,len(path))
            for standard,(net,steps) in best.items():
                c=counts[mode][standard]
                gain=net-float(origin[standard]);assert gain>=-1e-12
                c['assigned']+=1;c['origin_groundable']+=origin[standard]
                c['additional_groundable_after_motion']+=gain>0;c['sum_additional_utility']+=gain
                if gain>0:c['sum_extra_photos_of_least_cost_witness']+=steps
    output={}
    for mode,row in counts.items():
        output[mode]={}
        for standard,c in row.items():
            output[mode][standard]=dict(c,additional_utility_per_assigned=c['sum_additional_utility']/c['assigned'])
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(opportunity(a.folder,a.fit),indent=2)+'\n')
