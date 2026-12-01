"""Audit source dates and independently check every frozen current pose request."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path

from prepare import orders, pose_member


def read_plan(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def coordinate_order(camera, reference, uniform):
    frames=sorted(camera)
    if uniform:
        if len(frames)==1:
            return frames
        if len(frames)==2:
            return frames
        return [frames[0],frames[round((len(frames)-1)/2)],frames[-1]]
    distance=lambda a,b:sum((x-y)**2 for x,y in zip(a,b))
    if reference is not None:
        frames.sort(key=lambda f:(distance(camera[f], reference),f))
    selected=[]
    for f in frames:
        if all(distance(camera[f],camera[old])>=.75**2 for old in selected):
            selected.append(f)
            if len(selected)==3:
                break
    return selected


def run(work, graph_path, caption_path):
    tasks=orders(work/'tasks.zip')
    graph=read_plan(graph_path); captions=read_plan(caption_path)
    assert len(tasks)==45
    bags={b for t in tasks.values() for b in t['bagnames']}
    folder=work/'extracted'/'starbench_data'
    positions={}; incomplete=Counter()
    for b in bags:
        root=folder/b/'0'
        data=json.loads((root/pose_member(b)).read_bytes())
        positions[b]={int(r['start_frame']):r['base_position'] for r in data}
        seen={r['frame_idx'] for r in json.loads((root/'gt_annotations.json').read_bytes())}
        assert seen <= set(positions[b])
        if seen!=set(positions[b]):
            incomplete[b]=len(set(positions[b])-seen)
    date_counts=Counter(); scenes=Counter(); horizons=[]; lags=[]; prior_counts=[]
    frame_lists=Counter(); fetched={'symbolic':set(),'caption':set()}
    for uid,task in tasks.items():
        order=task['tasks'][0]
        curr=task['execution_bagname']
        visits=[(tuple(t),b) for b,t in task['bag_time_mapping']]
        assert visits==sorted(visits) and len(set(t for t,b in visits))==len(visits)
        at=tuple(order['temporal_cue_in_mem'])
        native_bag=task['bagnames'][order['target_bagname_memory']]
        assert (at,native_bag) in visits
        instant=lambda t:datetime.fromisoformat('T'.join(t))
        horizons.append((instant(visits[-1][0])-instant(visits[0][0])).total_seconds()/3600)
        lags.append((instant(visits[-1][0])-instant(at)).total_seconds()/3600)
        prior_counts.append(len(visits)-1)
        date_counts['requested_date_equals_execution_date']+=at==visits[-1][0]
        date_counts['requested_source_equals_execution_source_any_date']+=native_bag==curr
        date_counts['requested_prior_date_reuses_current_source']+=any(t==at and b==curr for t,b in visits[:-1])
        date_counts['any_prior_date_reuses_current_source']+=any(b==curr for t,b in visits[:-1])
        scenes[curr.split('_')[0]]+=1
        for instrument,plans in [('symbolic',graph),('caption',captions)]:
            for regime,all_orders in plans.items():
                trial=all_orders[uid]
                assert trial['current']==curr
                allowed=[(t,b) for t,b in visits[:-1] if regime=='all_preexecution' or b!=curr]
                for mode,arm in trial['arms'].items():
                    src=arm['source']
                    if src:
                        t,b,f=src[:3]
                        assert (tuple(t),b) in allowed
                        anchor=positions[b][f]
                    else:
                        anchor=None
                    expected=coordinate_order(positions[curr],anchor,mode=='uniform')
                    assert expected==arm['frames'], (uid,instrument,regime,mode)
                    fetched[instrument].update((curr,f) for f in expected)
                    frame_lists[instrument]+=1
    import statistics
    summary=lambda series:{'min':min(series),'median':statistics.median(series),'max':max(series)}
    return dict(source_task_archive_sha256=hashlib.sha256((work/'tasks.zip').read_bytes()).hexdigest(),
                task_list_count=len(tasks),scenes=scenes,source_tapes=len(bags),
                distinct_execution_tapes=len({t['execution_bagname'] for t in tasks.values()}),
                total_source_frame_positions=sum(len(x) for x in positions.values()),source_poses_without_native_frame_nodes=incomplete,
                authored_history_horizon_hours=summary(horizons),request_lookback_hours=summary(lags),prior_visits_per_order=summary(prior_counts),
                dated_tape_overlap_counts=date_counts,
                raw_pose_projections_checked=frame_lists,unique_requested_frames={k:len(v) for k,v in fetched.items()},
                requested_frames_in_both_instruments=len(fetched['symbolic'] & fetched['caption']),
                all_unique_requested_frames=len(fetched['symbolic'] | fetched['caption']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('work','graph_plan','caption_plan','out'):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    a.out.write_text(json.dumps(run(a.work,a.graph_plan,a.caption_plan),indent=2,sort_keys=True)+'\n')
