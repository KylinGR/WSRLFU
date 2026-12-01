"""Independently check budget, eligibility, paired histories and calibrated confusion counts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def rows_at(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def compare_tree(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max((compare_tree(v,b[k]) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((compare_tree(x,y) for x,y in zip(a,b)),default=0.)
    if isinstance(a,(float,int)):
        return abs(a-b)
    assert a==b
    return 0.


def main(args):
    base=args.work/'evaluations'
    assert not rows_at(base/'original/rows.jsonl')
    primary=args.repo/'results/procthor/native_232/primary'
    temporary=args.work/'paired_bootstrap.json'
    subprocess.run([sys.executable,args.repo/'scripts/bootstrap_paired_scenes.py','--input',primary/'paired_scene_metrics.csv','--output',temporary],check=True,stdout=subprocess.DEVNULL)
    err=compare_tree(read(temporary),read(primary/'paired_scene_bootstrap.json'))
    assert err<1e-12
    jobs=rows_at(base/'adapted/rows.jsonl');labels=rows_at(base/'adapted/classified.jsonl')
    result=read(base/'adapted/classified_summary.json')['methods']
    checks=Counter()
    scenes={}
    denominator=Counter()
    original_vocab=set(read(args.original)['vocabulary']);new_vocab=set(read(args.adapted)['vocabulary'])
    model=read(primary/'head_f1_cap_actions_8.json')['models']
    assert len(new_vocab)==24 and all(set(m['categories'])==new_vocab for m in model.values())
    for raw in sorted((args.work/'original/test').glob('scene_*')):
        exc=read(raw/'INELIGIBLE.json')
        cats=set(exc['normalized_scene_categories']);assert not cats&original_vocab
        adapted=args.work/'adapted/test'/raw.name
        done=read(adapted/'COMPLETE.json')
        hidden=read(adapted/'hidden.json');public=read(adapted/'public.json')
        views={v['view_id']:v['position_id'] for v in public['views']}
        assert set(hidden['vocabulary_presence'])==new_vocab
        present={c for c,flag in hidden['vocabulary_presence'].items() if flag}
        assert present==cats&new_vocab
        n_pos=len(present);gate=4<=n_pos<=len(new_vocab)-4
        assert done['positions']==40 and done['views']==160 and done['controlled_only']
        selected=[r for r in jobs if r['scene_id']==done['scene_id']]
        q={r['category'] for r in selected};starts=set(public['start_position_ids'])
        assert len(q)==(8 if gate else 0) and len(starts)==4
        assert len(selected)==len(q)*4*len(starts)
        if gate:
            assert len(q&present)==4 and len(q-present)==4
        for row in selected:
            ids=[o['view_id'] for o in row['history']]
            assert views[ids[0]]==row['start_position_id'] and len(ids)==len(set(ids))
            assert len(ids)==1+row['actions_taken'] and row['actions_taken']<=8
            actual=sum(public['geodesic_position_cost_m'][views[a]][views[b]] for a,b in zip(ids,ids[1:]))
            assert abs(actual-row['geodesic_m'])<1e-9 and actual<=20+1e-9
            checks['checked_transitions']+=len(ids)-1
        scenes[done['scene_id']]=dict(compiled_categories=len(cats),vocabulary_matches=len(present),eligible=gate,views=done['views'],queries=len(q))
    key=lambda r:(r['scene_id'],r['category'],r['start_position_id'],r['method'])
    assert len({key(r) for r in jobs})==len(jobs) and {key(r) for r in labels}=={key(r) for r in jobs}
    for method,summary in result.items():
        rows=[r for r in labels if r['method']==method]
        cells=Counter((r['prediction'],r['truth']) for r in rows)
        f1s=[]
        for label,value in [('yes',True),('no',False)]:
            tp=cells[label,value];fp=cells[label,not value]
            fn=sum(n for (k,t),n in cells.items() if k!=label and t==value)
            f1s.append(2*tp/(2*tp+fp+fn))
        assert abs(sum(f1s)/2-summary['macro_f1'])<1e-12
        assert len(rows)==summary['episodes']
    categories=sorted({r['category'] for r in jobs})
    output=dict(compiled_arms=2,compiled_scenes=len(scenes),eligible_scenes=sum(v['eligible'] for v in scenes.values()),
                release_bootstrap_resamples=read(temporary)['bootstrap']['resamples'],release_bootstrap_matching_to_12_decimal_places=True,
                original_eligible=0,scene_table=scenes,rollouts=len(jobs),native_start_category_dispatches=len(jobs)//4,
                source_training_categories_equal_archived_models=len(new_vocab),distinct_queried_categories=len(categories),
                house_category_queries=len({(r['scene_id'],r['category']) for r in jobs}),activity=dict(checks),post_head=result)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','work','original','adapted','out'):p.add_argument(name,type=Path)
    main(p.parse_args())
