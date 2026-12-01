"""Check every issued action, proposal, and held-out score directly against the recovered source members."""
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def take(row, idx):
    proposals=row.get('faster_rcnn_proposals')
    if proposals is None:return None
    score,x0,y0,x1,y1=map(float,[proposals[j][idx] for j in (3,4,5,6,7)])
    if x0<0 or y0<0 or x0>=x1 or y0>=y1:return None
    return [score,x0,y0,x1,y1]


def classify(data,target,pred,iou):
    if pred is None:return 'unknown'
    ids=set()
    x0,y0,x1,y1=pred[1:]
    for u,v,a,b,name,*_ in data['bounding_boxes']:
        intersection=max(0.,min(x1,a)-max(x0,u))*max(0.,min(y1,b)-max(y0,v))
        # Strict IoU>t, rearranged without division.
        if intersection*(1+iou)>iou*((x1-x0)*(y1-y0)+(a-u)*(b-v)):ids.add(int(name))
    if target in ids:return 'correct'
    if ids:return 'proved_other_name'
    if any(int(b[4])==target for b in data['bounding_boxes']):return 'unmatched_with_target'
    return 'unmatched_no_target'


def run(work,repo,summary):
    payload=read(work/'source_index.json')
    coverage=read(summary)
    actions=(work/'actions.json.gz').read_bytes()
    assert hashlib.sha256(actions).hexdigest()==coverage['sealed_trace_sha256']
    trajectories=json.loads(gzip.decompress(actions))
    params=read(work/'fit.json')
    conf=ast.parse((repo/'config.py').read_text())
    named=ast.literal_eval(next(n.value for n in conf.body if isinstance(n,ast.Assign) and n.targets[0].id=='instance_names'))
    record={}
    counters=Counter()
    for member,meta in payload['record_members'].items():
        scene=member.split('/')[1];raw=(work/'source_members'/(scene+'.json')).read_bytes()
        assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
        record[scene]=json.loads(raw)
    def eligible(scene,img):
        if scene not in record or img not in record[scene]:return None
        r=record[scene][img]
        c=r.get('rotate_cw','');w=r.get('rotate_ccw','')
        if c not in record[scene] or w not in record[scene] or len({img,c,w})!=3:return None
        if record[scene][c].get('rotate_ccw')!=img or record[scene][w].get('rotate_cw')!=img:return None
        return img,c,w
    # Fitting accesses only listed training images.
    jobs=[]
    with (repo/'test_setups'/'training_set').open() as f:
        for s,n,i in csv.reader(f):
            assert s not in params['test_scenes']
            t=eligible(s,i)
            if t:jobs.append((s,named[n],t))
    keys={(s,o,im) for s,o,seq in jobs for im in seq}
    assert len(keys)==params['unique_scene_name_images']
    vals=[]
    for s,o,i in keys:
        raw=record[s][i]
        p=take(raw,o-1)
        if p is not None:vals.append((p[0],classify(raw,o,p,.3)=='correct'))
    for label,p in params['levels'].items():
        thresholds=sorted(set(v for v,_ in vals))
        cutoff=None;bestcount=0
        for c in thresholds:
            subset=[good for score,good in vals if score>=c]
            if len(subset)>=10 and sum(subset)>=float(label)*len(subset):
                cutoff=c;bestcount=len(subset);break
        assert p['cut']==cutoff and p['signed']==bestcount
        counters['independently_refitted_cutoffs']+=1
    for group,runs in trajectories['groups'].items():
        originals=list(csv.reader((repo/'test_setups'/group).open()))
        expected=[(s,n,i) for s,n,i in originals if eligible(s,i)]
        assert [(r['scene'],r['name'],r['frames'][0]) for r in runs]==expected
        totals={}
        for row in runs:
            s=row['scene'];name=row['name'];obj=named[name]
            names=row['frames'];origin,cw,ccw=names
            assert tuple(names)==eligible(s,origin) and obj==row['obj']
            for label,episodes in row['episodes'].items():
                cutoff=params['levels'][label]['cut'];fixed=params['levels'][label]['fallback']
                picks={im:take(record[s][im],obj-1) for im in names}
                def accepts(p,eager):
                    return p is not None and (eager or (cutoff is not None and p[0]>=cutoff))
                midpoint=None if picks[origin] is None else (picks[origin][1]+picks[origin][3])/2
                directed=fixed if midpoint in (None,960) else 'cw' if midpoint>960 else 'ccw'
                for policy,ep in episodes.items():
                    eager=policy.startswith('eager')
                    if accepts(picks[origin],eager):expected_reads=[origin];idx=origin
                    elif policy in ('first','eager_first','terminal_gone'):expected_reads=[origin];idx=None
                    elif policy=='both':
                        expected_reads=list(names)
                        possible=[i for i in (cw,ccw) if accepts(picks[i],False)]
                        idx=max(possible,key=lambda i:picks[i][0],default=None)
                    else:
                        heading=directed if policy in ('directed','eager_directed') else fixed if policy=='train_fixed' else policy
                        endpoint=cw if heading=='cw' else ccw
                        expected_reads=[origin,endpoint]
                        idx=endpoint if accepts(picks[endpoint],eager) else None
                    pred=picks[idx] if idx else None
                    state='current' if idx else 'gone' if policy=='terminal_gone' else 'unknown'
                    assert (ep['reads'],ep['frame'],ep['pick'],ep['state'])==(expected_reads,idx,pred,state)
                    counters['checked_episode_decisions']+=1
                    counters['authorized_reads']+=len(expected_reads)
                    for iou in (.3,.5):
                        reason=classify(record[s][idx],obj,pred,iou) if idx else state
                        for rel in ('all',s):
                            k=f'{label}/iou{iou}/{rel}/{policy}'
                            counts=totals.setdefault(k,Counter())
                            counts.update(rows=1,signed=int(pred is not None),reads=len(expected_reads))
                            counts[reason]+=1
        for k,values in totals.items():
            official=coverage['policies'][group][k]
            for value in ('rows','signed','reads','correct','proved_other_name','unmatched_with_target','unmatched_no_target','unknown'):
                assert official[value]==values[value],(group,k,value)
                counters['checked_aggregate_cells']+=1
    return {'checks':dict(counters),'source_members_independently_hashed':len(record),
            'sealed_actions_sha256':coverage['sealed_trace_sha256'],
            'source_archive_sha256':payload['archive_sha256']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','repo','summary','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    out=run(a.work,a.repo,a.summary)
    a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
