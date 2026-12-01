"""Check published continuous heading labels and paired visibility on a second AVD planner export."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

EXPECTED='42412341401dda3443cfd9358bbea10cbdd3983729aa114106b1e213809cbc49'


def compute(path):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==EXPECTED
    with ZipFile(path) as z:
        def lines(name):
            return z.read('data_samples/'+name+'.txt').decode().splitlines()
        poses,graph,gt,dt = parse(lines)
    return {'source_sha256':digest, **measure(poses,graph,gt,dt)}


def parse(lines):
    poses=[tuple(map(float,s.removesuffix('.png').split('_')[::2])) for s in lines('ListView')]
    graph=[list(map(int,s.split())) for s in lines('MatrixG')]
    gt=[list(map(int,s.split())) for s in lines('MatrixL_gt')]
    dt=[list(map(int,s.split())) for s in lines('MatrixL_dt')]
    return poses,graph,gt,dt


def measure(poses,graph,gt,dt):
    assert len(poses)==len(graph)==len(gt)==len(dt)
    assert all(len(r)==34 and set(r)<=set((0,1)) for r in gt+dt)
    dis=[];angles=[]; deviations=[]
    labels=Counter(dict.fromkeys(('both','ccw_only','cw_only','neither'),0))
    found=labels.copy();paired=0
    for origin,(a,b,*rest) in enumerate(graph):
        if len({origin,a,b})!=3 or min(a,b)<0 or max(a,b)>=len(graph):continue
        if graph[a][1]!=origin or graph[b][0]!=origin:continue
        paired+=1
        x,y,head=poses[origin]
        for nxt in (a,b):
            i,j,h=poses[nxt]
            d=abs(((h-head+180)%360)-180)
            dis.append(math.hypot(i-x,j-y))
            angles.append(d);deviations.append(abs(30-d))
        for target in range(1,34):
            if gt[origin][target]:continue
            for c,p,q in ((labels,gt[a][target],gt[b][target]),
                          (found,gt[a][target]*dt[a][target],gt[b][target]*dt[b][target])):
                c['both' if p and q else 'ccw_only' if p else 'cw_only' if q else 'neither']+=1
    return dict(source_rows=len(graph),reciprocal_starts=paired,
        directed_edges=len(dis),xy_displacement_source_units={'median':median(dis),'max':max(dis),
        'at_most_0.05':sum(x<=.05 for x in dis),'at_most_0.10':sum(x<=.1 for x in dis)},
        turn_in_degrees={'min':min(angles),'max':max(angles),'median':median(angles),
        'median_deviation_from_30':median(deviations),'max_deviation_from_30':max(deviations)},
        previously_unwitnessed_opportunities=sum(labels.values()),annotated_endpoint_visibility=dict(labels),
        class_prediction_and_label_on_endpoint=dict(found))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();out=compute(a.archive)
    a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
