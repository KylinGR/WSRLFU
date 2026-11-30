"""Paired registered utility comparisons by source family and source-scope interventions."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from registry import family
from physical_amendment import TEST
from planner import PAIRS,MODES
from service import POLICIES,load_trees

def metrics(records):
    n=len(records)
    return dict(assigned=n,supported=sum(r['supported'] for r in records),unsupported=sum(r['unsupported'] for r in records),
                issued=sum(r['proof'] is not None for r in records),deferred=sum(r['proof'] is None for r in records),
                paid_images=sum(len(r['path']) for r in records),metres=sum(r['metres'] for r in records),
                blocked_microsteps=sum(r['collided_steps'] for r in records),mean_utility=float(np.mean([r['return_utility'] for r in records])))

def farther_than_10cm(run,left,right):
    if 'separations' in run:
        return run['separations']['/'.join(sorted((left,right)))]
    return bool(np.linalg.norm(np.array(run['paths'][left]['pose'][:3])-run['paths'][right]['pose'][:3])>.10)

def score(rows,full=True):
    observed={(r['scene'],r['seed']) for r in rows}
    expected={(s,k) for s,(i,n) in TEST.items() for k in range(i,i+n)}
    if full:assert observed==expected and len(rows)==len(expected)
    names=sorted({r['scene'] for r in rows});groups=sorted({family(s) for s in names})
    overall={};by_scene={};by_order={};by_family={}
    for p in POLICIES:
        def get(rs,mode=None):return [v for r in rs for k,v in sorted(r['jobs'].items()) if k.endswith('/'+p) and (mode is None or '/'+mode+'/' in k)]
        overall[p]=metrics(get(rows));by_scene[p]={s:metrics(get([r for r in rows if r['scene']==s])) for s in names};by_order[p]={m:metrics(get(rows,m)) for m in MODES};by_family[p]={g:metrics(get([r for r in rows if family(r['scene'])==g])) for g in groups}
    pairs={}
    for policy in POLICIES:
        cnt=Counter()
        for r in rows:
            for pair in PAIRS:
                aa,bb=[r['jobs']['/'.join(('+'.join(pair),m,policy))] for m in MODES];ap,bp=aa['path'],bb['path']
                cnt['all']+=1;cnt['different_path']+=ap!=bp;cnt['first_action_changed']+=ap[:1]!=bp[:1];cnt['both_supported']+=bool(aa['supported'] and bb['supported'])
                a0=r['paths']['']['symbol'];initial_open=not (a0[pair[0]]>=4 and a0[pair[1]]>=4)
                cnt['neither_contract_has_two_initial_accepted_boxes']+=initial_open
                if initial_open and ap[:1]!=bp[:1]:cnt['first_change_when_both_initially_lack_boxes']+=1
                if ap and bp and ap[0]!=bp[0]:
                    cnt['different_first_turn_while_both_move']+=1
                    if farther_than_10cm(r,ap[0],bp[0]):cnt['different_first_physical_positions_over_10cm']+=1
                if farther_than_10cm(r,ap,bp):
                    cnt['different_endpoints_over_10cm']+=1
                    if aa['supported'] and bb['supported']:cnt['both_supported_among_different_endpoints']+=1
                if ap!=bp and aa['supported'] and bb['supported']:cnt['both_supported_among_different_paths']+=1
                if aa['proof'] is not None and aa['proof'][0]!=aa['proof'][1]:
                    cnt['distributed_issued_with_different_sources']+=1
                    if aa['supported']:cnt['distributed_supported_by_different_sources']+=1
        pairs[policy]=dict(cnt)
    prim={};rng=np.random.default_rng(16899001);boot=rng.integers(0,len(groups),size=(20000,len(groups)))
    for p in ('shared_first','fixed'):
        group_n=np.array([by_family['specific'][g]['assigned'] for g in groups]);delta=np.array([by_family['specific'][g]['mean_utility']-by_family[p][g]['mean_utility'] for g in groups]);draw=(delta*group_n)[boot].sum(axis=1)/group_n[boot].sum(axis=1)
        prim[p]={'mean':overall['specific']['mean_utility']-overall[p]['mean_utility'],'simultaneous_95':np.quantile(draw,[.0125,.9875]).tolist(),'by_family':dict(zip(groups,delta.tolist()))}
    return dict(starts=len(rows),scenes=names,source_families=groups,policies=overall,scope_swaps=pairs,by_contract=by_order,by_scene=by_scene,by_family=by_family,primary=prim,registered_joint_positive=all(v['simultaneous_95'][0]>0 for v in prim.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('live',type=Path);p.add_argument('output',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();res=score(load_trees(a.live),not a.partial);a.output.write_text(json.dumps(res,indent=2)+'\n')
