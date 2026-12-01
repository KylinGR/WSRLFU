"""Second decision implementation directly from original view records, raw float32 crops and sealed routes."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zlib
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def verify(work,native,archive,output):
    source=read(work/'source.json')
    by_hash=sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):by_hash.update(block)
    assert by_hash.hexdigest()==source['archive_sha256']
    src=read(native/'source_index.json')
    labels={}
    for scene in source['test_scenes']:
        p=native/'source_members'/(scene+'.json');b=p.read_bytes()
        assert sha256(b).hexdigest()==src['record_members'][f'ActiveVisionDataset/{scene}/annotations_new.json']['sha256']
        labels[scene]=json.loads(b)
    gallery=read(work/'actor'/'gallery.json')
    test_homes={s[:8] for s in source['test_scenes']}
    for obj,v in gallery.items():
        hh=[scene[:8] for scene,k in v]
        assert len(set(hh))==len(hh) and not test_homes.intersection(hh)
        assert all('/cropped_object_proposals_bottlenecks/0/' in k for scene,k in v)
    jobs=read(work/'actor'/'test_jobs.json')
    groups=[f'{task}_{what}_objects_familiar_scenes' for what in ('unfamiliar','familiar') for task in ('exploration','approaching')]
    seq=[r for g in groups for r in jobs[g]]
    total=Counter();mismatch=Counter()
    @lru_cache(maxsize=35000)
    def vec(key):
        a=np.load(work/'actor'/'features'/key,allow_pickle=False)
        return np.asarray(a.astype(np.float64)/np.sqrt((a.astype(np.float64)**2).sum()),np.float32)
    @lru_cache(maxsize=1000)
    def templates(obj):
        return [vec(k) for _,k in gallery.get(str(obj),())]
    @lru_cache(maxsize=20000)
    def observation(scene,frame,obj,policy):
        raw=labels[scene][frame];rec=raw.get('faster_rcnn_proposals')
        if not rec:return None,float('-inf')
        eligible={}
        for idx in (range(33) if policy=='unnamed' else [obj-1]):
            x1,y1,x2,y2=(float(rec[z][idx]) for z in range(4,8))
            if min(x1,y1)<0 or x2<=x1 or y2<=y1:continue
            box=(x1,y1,x2,y2);native_score=float(rec[3][idx])
            eligible[box]=max(eligible.get(box,-float('inf')),native_score)
        winner=None;best=-float('inf')
        for box,sc in sorted(eligible.items()):
            if policy!='detector':
                shape=''.join(str(int(p)) for p in box)
                key=f'ActiveVisionDataset/{scene}/cropped_object_proposals_faster_rcnn_bottlenecks/0/{Path(frame).stem}_{shape}.npy'
                if not (work/'actor'/'features'/key).exists() or not templates(obj):continue
                sc=.5*(sc+max(float(np.clip(vec(key)@old,-1,1)) for old in templates(obj)))
            if sc>best:winner=list(box);best=sc
        return winner,best
    cuts=read(work/'calibration'/'frozen.json')
    for selected,values in cuts.items():
        for goal in ('f1','p80'):
            for policy in ('full','detector','unnamed'):
                rows=json.loads(gzip.decompress((work/'traces'/f'{selected}-{goal}-{policy}-0.gz').read_bytes()))
                threshold=values['detector' if policy=='detector' else 'fusion']
                ids=set(range(0,len(seq),43))|{0,1299,1300,1929,1930,3429,3430,len(seq)-1}
                for idx in sorted(ids):
                    scene,n,obj,frame=seq[idx];used=Counter();row=rows[idx]
                    reconstructed=[]
                    for k in range(13):
                        used[frame]+=1;box,score=observation(scene,frame,obj,policy)
                        if box is not None and threshold[goal] is not None and score>=threshold[goal]:
                            reconstructed.append([frame,'REPORT',box]);break
                        raw=labels[scene][frame]
                        order=['rotate_cw','rotate_ccw','forward','backward']
                        desired='forward'
                        if box is not None and score>=threshold['track']:
                            cx=(box[0]+box[2])/2
                            if cx<640:desired='rotate_ccw'
                            if cx>1280:desired='rotate_cw'
                        order.remove(desired);order.insert(0,desired)
                        available=[raw[a] for a in order if raw[a]]
                        if k>=12 or not available:
                            reconstructed.append([frame,'OPEN',None]);break
                        selected_frame=min(available,key=lambda x:used[x])
                        reconstructed.append([frame,selected_frame,None]);frame=selected_frame
                    assert reconstructed==row['events'],(idx,policy,selected,goal)
                    total['independent_native_routes']+=1
                    total['issued_native_actions']+=len(reconstructed)
    for key in {k for v in gallery.values() for s,k in v}:
        data=vec(key).astype('<f4').tobytes()
        full=1+min(len(data),len(zlib.compress(data)))
        assert 1<=full<=8193
        total['independently_opened_gallery_templates']+=1
    output.write_text(json.dumps(dict(archive_sha256=by_hash.hexdigest(),source_scenes=len(labels),
               guaranteed_disjoint_home_ids=sorted(test_homes),checks=total),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','native','archive','out'):p.add_argument(name,type=Path)
    a=p.parse_args();verify(a.work,a.native,a.archive,a.out)
