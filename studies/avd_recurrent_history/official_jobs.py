"""Replay the released recurrent actor on all 600 official jobs and audit forgotten incoming views."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from policy import RecurrentPolicy, World

LIMIT = 125
GROUPS = ('exploration', 'approaching')


def jobs(repo):
    tree = ast.parse((repo / 'config.py').read_text())
    field = next(s for s in tree.body if isinstance(s, ast.Assign) and getattr(s.targets[0], 'id', None) == 'instance_names')
    names = ast.literal_eval(field.value)
    result = defaultdict(list)
    for group in GROUPS:
        path = repo / 'test_setups' / (group + '_familiar_objects_unfamiliar_scenes')
        with path.open() as src:
            for idx, (room, target, frame) in enumerate(csv.reader(src)):
                result[room, names[target]].append((group, idx, frame))
    assert [sum(g==suite for rr in result.values() for g,_,_ in rr) for suite in GROUPS] == [400,200]
    return result


def outcome_token(actions, current, successors):
    # Nonnegative tokens indicate the next physically recorded viewpoint; -1 is a proposal at the known current view.
    return np.where(actions == 0, -1, successors[current, actions])


def save_gzip(path, value):
    raw = json.dumps(value, separators=(',',':'), sort_keys=True).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))


@torch.inference_mode()
def collect(a):
    policy = RecurrentPolicy(a.weights, device=a.device)
    full = {}
    for (room,target), cohort in jobs(a.repo).items():
        world = World(a.data,room,target,a.device)
        encoded = policy.encode(world)
        allowed = world.features[-1]
        initial_q, _ = policy.step(encoded,allowed)
        first = initial_q.argmax(1).cpu().numpy()
        source = np.arange(len(first))
        reached = outcome_token(first,source,world.successors)
        groups = defaultdict(list)
        for old,dest in enumerate(reached):
            if dest != -1 and dest != old:
                groups[int(dest), bool(world.present[old])].append(old)
        starts = [world.index[f] for _,_,f in cohort]
        required = set(starts)
        for prev in starts:
            dst = int(reached[prev])
            if dst != -1 and dst != prev:
                required.update(groups[dst,bool(world.present[prev])])
                if a.all_directions:
                    required.update(groups[dst,not bool(world.present[prev])])
                required.add(dst)  # Separately audited memory-reset comparator.
        subjects = sorted(required)
        paths = {}
        for low in range(0,len(subjects),128):
            ids = subjects[low:low+128]
            current = np.array(ids)
            states = None
            routes = [[] for _ in ids]
            for step in range(LIMIT):
                scores, states = policy.step(encoded[current],allowed[current],states)
                decisions = scores.argmax(1).cpu().numpy()
                if step == 0:
                    assert np.array_equal(decisions, first[current])
                nxt = outcome_token(decisions,current,world.successors)
                for i,(n,c,d) in enumerate(zip(current,decisions,nxt)):
                    routes[i].append([int(n),int(c),int(d)])
                current = np.where(nxt<0,current,nxt)
            paths.update(zip(ids,routes))
        label=f'{room}/{target}'
        full[label] = dict(names=world.names, official=[(s,i,world.index[f]) for s,i,f in cohort], 
                           membership=[[cur,bit,pre] for (cur,bit),pre in groups.items()],
                           present=world.present, paths=paths)
        print(label,len(cohort),len(subjects),flush=True)
    save_gzip(a.trace,full)


def geometry(row,target):
    # These three target IDs belong to no equivalent-object class in the original environment.
    assert target in (2,5,25)
    prediction = row.get('faster_rcnn_proposals')
    if not prediction:
        return False
    scaled = [int(float(prediction[i][target-1]) * (600 / 1920)) for i in range(4,8)]
    x,y,X,Y = scaled
    if x < 0 or y < 0 or X > 600 or Y > 338 or X<=x or Y<=y:
        return False
    for box in row['bounding_boxes']:
        if box[4]!=target:
            continue
        l,t,r,b = [int(v*(600/1920)) for v in box[:4]]
        inter = max(0,min(X,r)-max(x,l))*max(0,min(Y,b)-max(y,t))
        union = (X-x)*(Y-y)+(r-l)*(b-t)-inter
        if union>0 and inter/union>0.3:
            return True
    return False


def terminate(trace,valid,retry):
    for step,(cur,_,nxt) in enumerate(trace,1):
        if nxt<0:
            if valid[cur]:
                return step,'success'
            if not retry:
                return step,'wrong_proposal'
    return len(trace),'step_limit'


def quantify(rr):
    counts = Counter(assigned=len(rr))
    delays = Counter()
    for row in rr:
        m, stop, n, pre = row['membership'],row['stop'],row['compatible_origins'],row['common_decisions']
        counts[stop]+=1
        counts['total_executed_steps']+=row['steps']
        counts['executed_wrong_proposals']+=row['wrong_proposals']
        counts[m]+=1
        if m not in ('single_origin','multiple_origins'):
            continue
        counts['eligible_arrival']+=1
        if n==1:
            counts['single_origin_success']+=int(stop=='success')
            continue
        delays[pre]+=1
        counts['multiple_origins_on_successful_jobs']+=int(stop=='success')
        counts['common_decisions_total']+=pre
        counts['can_act_immediately']+=int(pre>0)
        counts['first_disagrees']+=int(pre==0)
        counts['can_displace_immediately']+=int(pre>0 and row['next_kind']=='displace')
        counts['can_sign_immediately']+=int(pre>0 and row['next_kind']=='proposal')
        counts['can_noop_immediately']+=int(pre>0 and row['next_kind']=='no_op')
        counts['at_least_two_decisions']+=int(pre>=2)
        counts['never_refine']+=int(pre==row['steps']-1)
        counts['success_without_refining']+=int(pre==row['steps']-1 and stop=='success')
        counts['driver_issued_early_action_on_successful_job']+=int(pre>0 and stop=='success')
        counts['forget_and_reset_changes_trajectory']+=int(row['reset_common_steps']<row['steps']-1)
        counts['forget_and_reset_diverges_immediately']+=int(row['reset_common_steps']==0)
    return {'counts':counts,'common_decisions_histogram_for_multiple_predecessors':delays}


def audit(a):
    data = json.loads(gzip.decompress(a.trace.read_bytes()))
    out = defaultdict(list)
    for key,case in data.items():
        room, target_string = key.split('/')
        source = json.loads((a.data/room/'annotations_new.json').read_bytes())
        valid = [geometry(source[n],int(target_string)) for n in case['names']]
        groups = {(j,bit):pre for j,bit,pre in case['membership']}
        paths = {int(k):r for k,r in case['paths'].items()}
        for suite,job,old in case['official']:
            actual = paths[old]
            cur,command,arrival = actual[0]
            assert cur==old
            for convention, retry in [('published_driver',False), ('environment_retry',True)]:
                n,stop = terminate(actual,valid,retry)
                row = dict(scene=room,target=int(target_string),suite=suite,idx=job,steps=n,stop=stop,
                           wrong_proposals=sum(nxt<0 and not valid[curr] for curr,c,nxt in actual[:n]),
                           membership='first_proposal' if command==0 else 'first_no_displacement',
                           compatible_origins=0,common_decisions=0)
                if arrival>=0 and arrival!=old:
                    candidates = groups[arrival,case['present'][old]]
                    assert old in candidates and n>=2
                    common = n-1
                    for step in range(1,n):
                        # All alternatives share the current view up to the first disagreement.
                        outputs = {paths[v][step][2] for v in candidates}
                        if len(outputs)>1:
                            common=step-1;break
                        assert all(paths[v][step][0]==actual[step][0] for v in candidates)
                    reset = next((i for i in range(n-1) if paths[arrival][i][2]!=actual[i+1][2]), n-1)
                    row.update(membership='multiple_origins' if len(candidates)>1 else 'single_origin',
                               compatible_origins=len(candidates), common_decisions=common, reset_common_steps=reset,
                               next_kind='proposal' if actual[1][2]<0 else ('no_op' if actual[1][2]==arrival else 'displace'))
                out[convention].append(row)
    counts = {}
    for rule,rows in out.items():
        assert len(rows)==600
        counts[rule] = {name:quantify(items) for name,items in [('all',rows),
                 *[(name,[r for r in rows if r['suite']==name]) for name in GROUPS],
                 *[(name,[r for r in rows if r['scene']==name]) for name in sorted({r['scene'] for r in rows})]]}
    record = dict(checkpoint_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                  sealed_label_blind_routes_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest(), estimates=counts)
    a.out.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    if a.details:save_gzip(a.details,out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('collect','audit'))
    for k in ('repo','data','weights','trace'):p.add_argument(k,type=Path)
    p.add_argument('--all-directions',action='store_true',help='Seal additional genuine arrivals for sensor/motor-history controls.');p.add_argument('--out',type=Path);p.add_argument('--details',type=Path);p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.mode=='collect':collect(a)
    else:
        if not a.out:p.error('audit requires --out')
        audit(a)
