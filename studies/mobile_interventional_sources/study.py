"""Fit only on the authors' training requests, seal matched one-turn search, and score after purchase."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

from acquire import dump

TRAIN = 'training_set'
TEST = ('exploration_familiar_objects_unfamiliar_scenes','approaching_familiar_objects_unfamiliar_scenes')
POLICIES = ('first', 'terminal_gone', 'cw', 'ccw', 'train_fixed', 'directed', 'both', 'eager_first', 'eager_directed')
DIRECTIONS = ('cw','ccw')


def load(path):
    return json.loads(path.read_bytes())


def targets(repo):
    module = ast.parse((repo/'config.py').read_text())
    item = next(node for node in module.body if isinstance(node, ast.Assign) and
                isinstance(node.targets[0],ast.Name) and node.targets[0].id=='instance_names')
    return ast.literal_eval(item.value)


def jobs(repo, group):
    names = targets(repo)
    with (repo/'test_setups'/group).open() as f:
        return [(scene,name,names[name],image) for scene,name,image in csv.reader(f)]


class Source:
    def __init__(self, work, source):
        self.path = work / source

    @lru_cache(maxsize=2)
    def scene(self, name):
        return load(self.path/(name+'.json'))

    def at(self, scene, image):
        if self.path.name=='optics':
            return load(self.path/scene/(image+'.json'))
        return self.scene(scene)[image]


def pair(graph, scene, image):
    if not (graph.path/(scene+'.json')).is_file(): return None,'missing_scene'
    frames = graph.scene(scene)
    if image not in frames: return None,'missing_start'
    cw, ccw = frames[image]
    if cw not in frames or ccw not in frames: return None,'missing_endpoint'
    if len({image,cw,ccw})!=3: return None,'repeated_pose'
    if frames[cw][1]!=image or frames[ccw][0]!=image: return None,'nonreciprocal'
    return (cw,ccw),'paired'


def box(optics, scene, image, obj):
    values = optics.at(scene,image)
    if values is None: return None
    if len(values)!=8 or not all(len(feature)==33 for feature in values):
        raise ValueError('Unexpected Faster R-CNN feature schema')
    index=obj-1
    x1,y1,x2,y2 = (float(values[k][index]) for k in (4,5,6,7))
    score = float(values[3][index])
    if not all(math.isfinite(v) for v in (x1,y1,x2,y2,score)):
        return None
    if x2<=x1 or y2<=y1 or min(x1,y1)<0: return None
    return [score,x1,y1,x2,y2]


def iou(a,b):
    iw = max(0,min(a[2],b[2])-max(a[0],b[0]))
    ih = max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=iw*ih
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.


def grade(labels,scene,image,obj,pick,threshold=.3):
    observed=labels.at(scene,image)
    present=any(int(row[4])==obj for row in observed)
    if pick is None:return 'unknown',present
    match={int(row[4]) for row in observed if iou(pick[1:],row[:4])>threshold}
    if obj in match:return 'correct',present
    if match:return 'other',present
    return ('unmatched_with_target' if present else 'unmatched_no_target'),present


def fits(records, goal):
    bins = defaultdict(Counter)
    for score, good in records:
        bins[score].update(n=1,correct=int(good))
    counts=Counter()
    best=None
    for score,b in sorted(bins.items(),reverse=True):
        counts.update(b)
        if counts['n']>=10 and counts['correct']/counts['n']>=goal:
            best={'cut':score,'signed':counts['n'],'correct':counts['correct']}
    return best or {'cut':None,'signed':0,'correct':0}


def qualifies(pick, cutoff):
    return pick is not None and cutoff is not None and pick[0]>=cutoff


def fit(work,repo):
    graph=Source(work,'graph'); optics=Source(work,'optics');labels=Source(work,'reference')
    train=jobs(repo,TRAIN)
    heldout={s for g in TEST for s,_,_,_ in jobs(repo,g)}
    assert not heldout.intersection(s for s,_,_,_ in train)
    records={}; starts=[]; coverage=Counter()
    for scene,_,obj,im in train:
        views,reason=pair(graph,scene,im);coverage[reason]+=1
        if views is None:continue
        starts.append((scene,obj,im,*views))
        for frame in (im,*views):
            key=(scene,obj,frame)
            if key not in records:
                picked=box(optics,scene,frame,obj)
                records[key]=(picked,grade(labels,scene,frame,obj,picked)[0]=='correct')
    cuts={}
    for goal in (.8,.9):
        sel=fits([(pick[0],good) for pick,good in records.values() if pick is not None],goal)
        counts=Counter(cw=0,ccw=0)
        for scene,obj,im,cw,ccw in starts:
            if qualifies(records[scene,obj,im][0],sel['cut']):continue
            for direction,frame in [('cw',cw),('ccw',ccw)]:
                p,good=records[scene,obj,frame]
                counts[direction]+=int(qualifies(p,sel['cut']) and good)
        sel.update(fallback='ccw' if counts['ccw']>counts['cw'] else 'cw',training_unresolved_endpoint_yields=dict(counts))
        cuts[str(goal)]=sel
    return dict(training_rows=len(train),training_coverage=dict(coverage),unique_scene_name_images=len(records),
                training_scenes=sorted({s for s,_,_,_ in train}),test_scenes=sorted(heldout),levels=cuts)


def act(policy, frames, read, cutoff, fallback):
    """The only operation returning detector values records a paid read of that image."""
    first=read(frames[0])
    eager = policy.startswith('eager')
    if (first is not None and eager) or qualifies(first,cutoff):return frames[0],first,'current'
    if policy in ('first','eager_first','terminal_gone'):
        return None,None,'gone' if policy=='terminal_gone' else 'unknown'
    if policy=='both':
        candidates=[(img,read(img)) for img in frames[1:]]
        eligible=[v for v in candidates if qualifies(v[1],cutoff)]
        if eligible:
            img,pick=max(eligible,key=lambda item:item[1][0]);return img,pick,'current'
        return None,None,'unknown'
    direction=fallback if policy=='train_fixed' else policy
    if policy in ('directed','eager_directed'):
        # The author package stores the 1920-wide source-coordinate box.
        midpoint=(first[1]+first[3])/2 if first is not None else 960.
        direction = 'cw' if midpoint>960 else 'ccw' if midpoint<960 else fallback
    idx=DIRECTIONS.index(direction)+1
    proposal=read(frames[idx])
    if (eager and proposal is not None) or qualifies(proposal,cutoff):return frames[idx],proposal,'current'
    return None,None,'unknown'


def acquire(work,repo,parameters):
    graph=Source(work,'graph'); optics=Source(work,'optics')
    jobs_by_group={}; coverage={}
    for group in TEST:
        source=jobs(repo,group); group_runs=[]; counts=Counter()
        for scene,name,obj,im in source:
            views,status=pair(graph,scene,im);counts[status]+=1
            if views is None:continue
            frames=(im,*views); episodes={}
            for level,fitrow in parameters['levels'].items():
                episodes[level]={}
                for policy in POLICIES:
                    reads=[]
                    def allowed(img):
                        if img not in frames or img in reads:
                            raise ValueError('Unexpected image request')
                        reads.append(img)
                        return box(optics,scene,img,obj)
                    image,pick,state=act(policy,frames,allowed,fitrow['cut'],fitrow['fallback'])
                    episodes[level][policy]=dict(reads=reads,frame=image,pick=pick,state=state)
            group_runs.append(dict(scene=scene,name=name,obj=obj,frames=frames,episodes=episodes))
        jobs_by_group[group]=group_runs
        coverage[group]={'all_rows':len(source),'unique_rows':len(set(source)),'coverage':dict(counts)}
    return {'coverage':coverage,'groups':jobs_by_group}


def add(dst, **values):
    dst.update({k:int(v) for k,v in values.items()})


def score(work,traces):
    labels=Source(work,'reference');results={}; paired={}
    seen_in_scan={}
    for group,rows in traces['groups'].items():
        buckets=defaultdict(Counter); effects=defaultdict(Counter)
        for row in rows:
            scene,obj,frames=row['scene'],row['obj'],row['frames']
            if scene not in seen_in_scan:
                seen_in_scan[scene]={int(box[4]) for boxes in labels.scene(scene).values() for box in boxes}
            room_witness=any(any(int(x[4])==obj for x in labels.at(scene,f)) for f in frames)
            for level,policies in row['episodes'].items():
                for overlap in (.3,.5):
                    outcomes={}
                    for policy,ep in policies.items():
                        sign=ep['state']=='current'
                        reason=grade(labels,scene,ep['frame'],obj,ep['pick'],overlap)[0] if sign else ep['state']
                        outcomes[policy]=reason
                        for room in ('all',scene):
                            b=buckets[f'{level}/iou{overlap}/{room}/{policy}']
                            add(b,rows=1,reads=len(ep['reads']),extra_reads=len(ep['reads'])-1,
                                signed=sign,correct=reason=='correct',proved_other_name=reason=='other',
                                unmatched_with_target=reason=='unmatched_with_target',unmatched_no_target=reason=='unmatched_no_target',
                                unknown=reason=='unknown',gone_recorded_nearby_target=reason=='gone' and room_witness,
                                gone_without_local_witness=reason=='gone' and not room_witness,
                                gone_refuted_anywhere_in_scan=reason=='gone' and obj in seen_in_scan[scene],
                                gone_unadjudicated_whole_scan=reason=='gone' and obj not in seen_in_scan[scene])
                    if outcomes['first']!='unknown':continue
                    a=outcomes['cw']=='correct';b=outcomes['ccw']=='correct'
                    fixed=outcomes['train_fixed']=='correct';directed=outcomes['directed']=='correct'
                    for room in ('all',scene):
                        e=effects[f'{level}/iou{overlap}/{room}']
                        add(e,unresolved=1,both=a and b,cw_only=a and not b,ccw_only=b and not a,neither=not (a or b),
                            directed_only=directed and not fixed,fixed_only=fixed and not directed,
                            directed_changed_from_training_heading=policies['directed']['reads']!=policies['train_fixed']['reads'])
        for k in list(buckets):
            if k.endswith('/cw'):
                other=buckets[k[:-2]+'ccw']
                buckets[k[:-2]+'fair_coin_expectation']={f:(v+other[f])/2 for f,v in buckets[k].items()}
        results[group]=buckets;paired[group]=effects
    return dict(coverage=traces['coverage'],policies=results,paired_initially_unresolved=paired)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['fit','acquire','score'])
    parser.add_argument('work',type=Path)
    parser.add_argument('repo',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();w=args.work
    if args.mode=='fit':
        dump(args.output,fit(w,args.repo))
    elif args.mode=='acquire':
        results=acquire(w,args.repo,load(w/'fit.json'))
        args.output.write_bytes(gzip.compress(json.dumps(results,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    else:
        data=(w/'actions.json.gz').read_bytes()
        summary=score(w,json.loads(gzip.decompress(data)))
        summary['sealed_trace_sha256']=hashlib.sha256(data).hexdigest()
        dump(args.output,summary)
