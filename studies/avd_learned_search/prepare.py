"""Build disjoint training, recorded-view and native-scoring interfaces from original author releases."""
import argparse
import ast
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

GROUPS=('exploration_familiar_objects_unfamiliar_scenes','approaching_familiar_objects_unfamiliar_scenes')
ACTIONS=('rotate_cw','rotate_ccw','forward','backward')


def save(dest,x):
    dest.write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')


def catalog(repo,group):
    mod=ast.parse((repo/'config.py').read_text())
    field=next(n for n in mod.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='instance_names')
    names=ast.literal_eval(field.value)
    assert names['background']==0 and max(names.values())==33
    with (repo/'test_setups'/group).open() as f:return [(s,n,names[n],k) for s,n,k in csv.reader(f)]


def member(scene,folder,im,box):
    return f"ActiveVisionDataset/{scene}/{folder}/0/{Path(im).stem}_"+''.join(str(int(v)) for v in box)+'.npy'


def prepare(work,source,repo,archive,index):
    work.mkdir(parents=True,exist_ok=True)
    all_names=set(index.read_text().splitlines())
    src=json.loads((source/'source_index.json').read_bytes())
    assert src['archive_bytes']==archive.stat().st_size
    # The 6.36 GB source is checked by the original acquisition utility; also hash this exact archive independently.
    digest=hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
    assert digest.hexdigest()==src['archive_sha256']
    train=catalog(repo,'training_set');tests={k:catalog(repo,k) for k in GROUPS}
    trainhomes=sorted({s for s,n,i,f in train});testhomes=sorted({s for group in tests.values() for s,n,i,f in group})
    assert len(train)==675 and [len(tests[k]) for k in GROUPS]==[400,200] and not set(trainhomes)&set(testhomes)
    def original(scene):
        p=source/'source_members'/(scene+'.json')
        b=p.read_bytes()
        assert hashlib.sha256(b).hexdigest()==src['record_members'][f'ActiveVisionDataset/{scene}/annotations_new.json']['sha256']
        return json.loads(b)
    gallery={};needed=set();calrows={};testrows={};gt={};summary=defaultdict(int)
    for s in trainhomes+testhomes:
        frames=original(s)
        if s in trainhomes:
            choices=defaultdict(list)
            for k,r in frames.items():
                for item in r['bounding_boxes']:
                    box=item[:4];obj=int(item[4]);area=(box[2]-box[0])*(box[3]-box[1])
                    path=member(s,'cropped_object_proposals_bottlenecks',k,box)
                    if area>0 and path in all_names:choices[obj].append((-area,k,box,path))
            for obj,options in sorted(choices.items()):
                path=min(options)[3];gallery.setdefault(str(obj),[]).append([s,path]);needed.add(path)
            goals=[(i,k) for scene,n,i,k in train if scene==s]
            viewset={(i,node) for i,k in goals for node in [k,frames[k]['rotate_cw'],frames[k]['rotate_ccw']] if node}
        else:
            targets={obj for rows in tests.values() for scene,n,obj,k in rows if s==scene}
            viewset={(obj,k) for obj in targets for k in frames}
            testrows[s]={};gt[s]={k:r['bounding_boxes'] for k,r in frames.items()}
        for obj,k in sorted(viewset):
            r=frames[k];p=r.get('faster_rcnn_proposals');rec=None
            if p:
                j=obj-1;box=[float(p[z][j]) for z in (4,5,6,7)]
                if box[0]>=0 and box[1]>=0 and box[2]>box[0] and box[3]>box[1]:
                    path=member(s,'cropped_object_proposals_faster_rcnn_bottlenecks',k,box)
                    rec=[float(p[3][j]),box,path if path in all_names else None]
                    if rec[-1]:needed.add(path)
                    else:summary['absent_rpn_feature_members']+=1
            if s in trainhomes:
                calrows[s,obj,k]=(rec,r['bounding_boxes'])
            else:
                t=testrows[s].setdefault(k,dict(edges={a:r[a] for a in ACTIONS if r[a]},proposals={}))
                t['proposals'][str(obj)]=rec
    save(work/'gallery.json',gallery);save(work/'test_actor.json',testrows);save(work/'test_evaluation.json',gt)
    save(work/'training.json',[[s,obj,k,p,y] for (s,obj,k),(p,y) in sorted(calrows.items())]);save(work/'test_jobs.json',tests)
    names=work/'needed.txt';names.write_text('\n'.join(sorted(needed))+'\n')
    store=work/'features';store.mkdir(exist_ok=True)
    if not all((store/n).is_file() for n in needed):
        subprocess.run(['tar','-xzf',str(archive.resolve()),'-C',str(store),'-T',str(names.resolve()),'--no-same-owner','--no-same-permissions'],check=True)
    summary.update(archive_sha256=digest.hexdigest(),training_rows=len(train),test_rows=sum(map(len,tests.values())),
                   unique_train_views=len(calrows),gallery_templates=sum(map(len,gallery.values())),feature_members_extracted=len(needed),
                   frames_by_test_scene={s:len(t) for s,t in testrows.items()},source_archive_file_members=src['counts']['all_files'])
    save(work/'source.json',dict(summary));print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','source','repo','archive','index'):p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.work,a.source,a.repo,a.archive,a.index)
