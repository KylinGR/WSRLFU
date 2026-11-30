"""After the native primary trial, identify which observable source, detector or choice limits each registered order."""
import argparse,json
from collections import Counter
from pathlib import Path
from itertools import product
from planner import PAIRS,MODES,READ,METRE,tier
def inspect(trees,live,fit):
    rates=json.loads(fit.read_bytes())['precision'];totals={};cross=Counter();audit=Counter();examples={}
    for f in sorted(trees.glob('*/*.json')):
        t=json.loads(f.read_bytes());l=json.loads((live/t['scene']/f.name).read_bytes())
        for p,r in l['paths'].items():
            co=t['paths'][p]
            audit['demanded_prefixes']+=1
            audit['identical_rgb']+=r['pixels']==co['pixels']
            audit['identical_semantic']+=r['segmentation']==co['segmentation']
            audit['identical_detected_symbols']+=r['symbol']==co['symbol']
            audit['identical_localized_flags']+=r['localized']==co['localized']
            audit['identical_pose']+=r['pose']==co['pose']
        for a,b in PAIRS:
            preferred={}
            for mode in MODES:
                available=set();min_cost=float('inf');cheapest=set()
                ceilings=Counter()
                for route in t['paths']:
                    rows=[t['paths'][route[:i]] for i in range(len(route)+1)]
                    candidates=[(i,j) for i in range(len(rows)) for j in range(len(rows)) if i==j or mode=='separate']
                    source=any(rows[i]['source'].get(a) and rows[j]['source'].get(b) for i,j in candidates)
                    detector=any(rows[i]['symbol'][a]>=4 and rows[j]['symbol'][b]>=4 and rows[i]['localized'][a] and rows[j]['localized'][b] for i,j in candidates)
                    def expected(pair):
                        i,j=pair
                        return rates[a]['rate'][tier(rows[i]['symbol'][a])]*rates[b]['rate'][tier(rows[j]['symbol'][b])]
                    use=max(candidates,key=expected);i,j=use
                    licensed=expected(use)>.5 and rows[i]['localized'][a] and rows[j]['localized'][b]
                    assert not detector or source
                    assert not licensed or detector
                    ceilings.update(k for k,flag in [('source',source),('detector',detector),('registered_reader',licensed)] if flag)
                    if not route:
                        if source:ceilings['origin_source']+=1
                        if licensed:ceilings['origin_reader']+=1
                    if source:
                        cost=READ*len(route)+METRE*sum(r['travel'] for r in rows[1:])
                        first=route[:1] or 'stop'
                        if cost<min_cost-1e-8:min_cost=cost;cheapest={first}
                        elif abs(cost-min_cost)<=1e-8:cheapest.add(first)
                specific=l['jobs'][f'{a}+{b}/{mode}/specific']
                assert not specific['supported'] or ceilings['registered_reader']>0
                c=totals.setdefault(mode,Counter())
                for k in ('source','detector','registered_reader','origin_source','origin_reader'):c[k]+=ceilings[k]>0
                c['assigned']+=1;c['actual_supported']+=specific['supported'];c['actual_unsupported']+=specific['unsupported']
                c['online_without_complete_reachable_proof']+=ceilings['source']==0
                c['lost_at_detector']+=ceilings['source']>0 and ceilings['detector']==0
                c['lost_at_evidence_selection_or_confidence_gate']+=ceilings['detector']>0 and ceilings['registered_reader']==0
                c['lost_at_route_or_stopping']+=ceilings['registered_reader']>0 and not specific['supported']
                preferred[mode]=(min_cost,cheapest,ceilings['registered_reader']>0)
            ds,fs,rs=preferred['separate'];dj,fj,rj=preferred['joint'];cross['paired_orders']+=1
            assert ds<=dj+1e-8
            if fs and not fj:cross['source_separate_only']+=1
            if rs and not rj:cross['correct_frozen_reader_separate_only']+=1
            if fs and fj:
                cross['source_both_feasible']+=1
                if ds<dj-1e-8:cross['source_minimum_price_strictly_lower_for_separate']+=1
                if not fs&fj:cross['source_disjoint_optimal_first_choices_both_feasible']+=1
            key='distributed_only' if fs and not fj else ('different_optimal_first' if fs and fj and not fs&fj else None)
            if key and key not in examples:
                examples[key]={'scene':t['scene'],'seed':t['seed'],'categories':[a,b],'separate_min_cost':ds,'joint_min_cost':dj if fj else None,'separate_first':sorted(fs),'joint_first':sorted(fj)}
    return {'jobs':{k:dict(x) for k,x in totals.items()},'scope':dict(cross),'native_tree_replay':dict(audit),'lexicographically_first_source_examples':examples}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('tree',type=Path);p.add_argument('live',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(inspect(a.tree,a.live,a.fit),indent=2)+'\n')
