"""Replay the author's next view and claim for all predeclared equal-cost old-camera variants."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from compare_names import load_module

METHOD = 'safevantage_dc_full'


def read(path):
    return json.loads(path.read_bytes())


def rows_at(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def frozen_prediction(head, model, row):
    x,pair = head.build_matrix([row],model['categories'])
    probability = head.predict(x,np.array(model['mean']),np.array(model['std']),model['intercept'],np.array(model['coefficients']))[0]
    d = model['decision']
    if probability >= d['yes_probability'] and pair[(d['pair_support_threshold'],d['pair_radius_m'])][0]:
        return 'yes'
    return 'no' if probability <= d['no_probability'] else 'wait'


def run(scene, repo, work, vocabulary):
    ev = load_module(repo/'src/safevantage/procthor/evaluate_procthor.py','native')
    head = load_module(repo/'src/analysis/procthor/evaluate_head_f1_cap.py','head')
    model = read(repo/'results/procthor/native_232/primary/head_f1_cap_actions_8.json')['models'][METHOD]
    outcome = read(repo/'results/procthor/native_232/ablation/fitted_outcome_model.json')
    src = work/'adapted/test'/f'scene_{scene:05d}'
    public,hidden = read(src/'public.json'),read(src/'hidden.json')
    public['_room_geometry_features'] = ev.room_geometry(public)
    public['_view_geometry_features'] = ev.view_geometry(public,public['_room_geometry_features'])
    base = work/'evaluations/adapted'
    rows = [r for r in rows_at(base/f'scene_{scene:05d}/rows.jsonl') if r['method']==METHOD]
    reference = {(r['category'],r['start_position_id']):r['prediction'] for r in rows_at(base/'classified.jsonl') if r['method']==METHOD and r['scene_id']==scene}
    bank = ev.controlled_observations(public,hidden)
    priors = ev.cooccurrence_weights(read(vocabulary))
    views = ev.view_lookup(public)
    geodesic = public['geodesic_position_cost_m']
    truth = {v['view_id']:v['visible_fraction'] for v in hidden['views']}
    totals = defaultdict(Counter)
    witnesses = []
    natural = defaultdict(list)

    for row in rows:
        cat = row['category']
        start = row['start_position_id']
        initial, current = [r['view_id'] for r in row['history'][:2]]
        def observed(i):
            return ev.enrich_observation(views[i],bank,cat)
        def choose(h, spent):
            action = ev.choose_action(METHOD,scene,cat,len(h)-1,public,h,.55,spent,20,.75,2.,.10,1.,1.,.20,1.40,.35,.35,.50,.25,.20,'coverage',1.,1e9,priors[cat],None,{},outcome,False)
            return action
        def claim(h):
            return ev.decide(h,len(geodesic),.55,.65,.25)

        actual = row['history']
        past = 0.
        for i in range(1,len(actual)-1):
            past += geodesic[actual[i-1]['position_id']][actual[i]['position_id']]
            natural[(cat,i,actual[i]['view_id'])].append(dict(start=start,spent=past,action=actual[i+1]['view_id'],claim=claim(actual[:i+1]),old_visible=truth[initial].get(cat,0.)>=1e-4))
        cases = []
        for origin in range(start*4,start*4+4):
            if origin==current: continue
            old = observed(origin)
            act0 = choose([old],0.)
            reachable = act0 is not None and act0[0]==current
            h = [old,observed(current)]
            cost = geodesic[start][views[current]['position_id']]
            act1 = choose(h,cost)
            assert act1 is not None
            current_claim = claim(h)
            terminal = None
            continuation = None
            if reachable:
                for _ in range(7):
                    action = act1 if len(h)==2 else choose(h,cost)
                    if action is None: break
                    i, travel = action
                    h.append(observed(i))
                    cost += travel
                continuation = tuple(o['view_id'] for o in h[2:])
                terminal = frozen_prediction(head,model,dict(row,history=h,actions_taken=len(h)-1,geodesic_m=cost))
            if origin==initial:
                assert reachable and continuation==tuple(o['view_id'] for o in actual[2:])
                assert terminal==reference[(cat,start)] and abs(cost-row['geodesic_m'])<1.e-9
            cases.append(dict(old=origin,action=act1[0],claim=current_claim,old_visible=truth[origin].get(cat,0.)>=1e-4,
                              support=old['score']>=.55,reachable=reachable,continuation=continuation,terminal=terminal))
        for label,grp in [('same_position_orientations',cases),('greedy_reachable', [c for c in cases if c['reachable']])]:
            count = totals[label]; count['jobs']+=1;count['histories']+=len(grp)
            if len(grp)<2:continue
            count['multiple']+=1
            def different(field):
                return len({c[field] for c in grp})>1
            common = not different('action')
            count['all_same_next']+=common
            for field in ('claim','old_visible','support'):
                varied=different(field)
                count['varies_'+field]+=varied
                count['all_same_next_varies_'+field]+=common and varied
                count['different_next_varies_'+field]+=not common and varied
            count['all_same_next_changes_position']+=common and views[grp[0]['action']]['position_id']!=views[current]['position_id']
            count['all_same_next_changes_position_varies_old_visible']+=common and different('old_visible') and views[grp[0]['action']]['position_id']!=views[current]['position_id']
            if label=='greedy_reachable':
                count['all_same_continuation']+=not different('continuation')
                count['all_same_continuation_varies_terminal']+=(not different('continuation')) and different('terminal')
                count['all_same_continuation_varies_old_visible']+=(not different('continuation')) and different('old_visible')
                count['all_same_next_varies_terminal']+=common and different('terminal')
                count['all_same_next_later_path_diverges']+=common and different('continuation')
                if common and different('continuation'):
                    paths = [c['continuation'] for c in grp]
                    end = max(map(len,paths))
                    divergence = next(i+2 for i in range(end) if len({path[i] if i < len(path) else None for path in paths})>1)
                    count['first_different_acquisition_'+str(divergence)]+=1
                if common and (different('claim') or different('old_visible') or different('terminal')):
                    witnesses.append(dict(category=cat,start=start,current=current,cases=grp))

    for ident,group in natural.items():
        for a,b in combinations(group,2):
            for label in ['official_same_camera']+(['official_same_camera_exact_cost'] if a['spent']==b['spent'] else []):
                count=totals[label];count['pairs']+=1
                same=a['action']==b['action'];count['same_next']+=same
                for key in ['claim','old_visible']:
                    different=a[key]!=b[key]
                    count['varies_'+key]+=different;count['same_next_varies_'+key]+=same and different
    return dict(scene=scene,counts={k:dict(v) for k,v in totals.items()},witnesses=witnesses)


def main(a):
    scenes = sorted(int(p.name.split('_')[-1]) for p in (a.work/'adapted/test').glob('scene_*'))
    one = partial(run,repo=a.repo,work=a.work,vocabulary=a.adapted)
    with ProcessPoolExecutor(a.workers) as pool:
        outs = list(pool.map(one,scenes))
    totals = defaultdict(Counter)
    for r in outs:
        for group,counts in r['counts'].items():
            totals[group].update(counts)
    a.private.write_text(json.dumps(outs,sort_keys=True)+'\n')
    result = dict(method=METHOD,counts={k:dict(v) for k,v in totals.items()},by_scene={r['scene']:r['counts'] for r in outs})
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','work','adapted','private','output'): p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=3)
    main(p.parse_args())
