"""Construct actor-only observations and exempt training data; keep current boxes in a separate scorer directory."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'avd_learned_search'
spec = importlib.util.spec_from_file_location('registered_avd_preparation', PREVIOUS/'prepare.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
GROUPS = tuple(f'{task}_{object_type}_objects_familiar_scenes'
               for object_type in ('unfamiliar','familiar') for task in ('exploration','approaching'))
ACTIONS = previous.ACTIONS
read = lambda path: json.loads(path.read_bytes())
write = previous.save


def home(scene):
    return scene.rsplit('_',1)[0]


def prepare(native,repo,prior,archive,work):
    if work.exists() and any(work.iterdir()):
        raise ValueError('Supply an empty output directory')
    actor=work/'actor';scorer=work/'score';cal=work/'calibration'
    for directory in (actor,scorer,cal):
        directory.mkdir(parents=True)
    index=read(native/'source_index.json')
    assert sha256((prior/'fit.json').read_bytes()).hexdigest()=='909b38d1516d4124a832bdda3e046a3295acc10894ad13265c2437ce4d65342a'
    members=set((prior/'archive-index.txt').read_text().splitlines())
    jobs={g:previous.catalog(repo,g) for g in GROUPS}
    assert [len(jobs[g]) for g in GROUPS]==[1300,630,1500,750]
    test_scenes=sorted({s for pop in jobs.values() for s,n,o,i in pop})
    prohibited={home(s) for s in test_scenes}
    novel={o for g in GROUPS[:2] for s,n,o,i in jobs[g]}
    train_names={o for s,n,o,i in previous.catalog(repo,'training_set')}
    assert not novel & train_names
    write(actor/'test_jobs.json',jobs)
    gallery={}
    for obj,entries in read(prior/'gallery.json').items():
        selected={}
        for room,key in sorted(entries):
            if home(room) not in prohibited:
                selected.setdefault(home(room),[room,key])
        gallery[obj]=list(selected.values())
    write(actor/'gallery.json',gallery)
    training=[r for r in read(prior/'training.json') if home(r[0]) not in prohibited]
    assert not novel.intersection(r[1] for r in training)
    write(cal/'training.json',training)
    shutil.copyfile(prior/'fit.json',cal/'original.json')
    current={};all_candidates={};truth={};needed=set()
    for rows in gallery.values():
        needed.update(k for _,k in rows)
    # Calibration cutoffs can only see the retained original, older training cases.
    needed.update(row[3][2] for row in training if row[3] and row[3][2])
    counts=Counter()
    for s in test_scenes:
        source=native/'source_members'/(s+'.json')
        assert sha256(source.read_bytes()).hexdigest()==index['record_members'][f'ActiveVisionDataset/{s}/annotations_new.json']['sha256']
        frames=read(source);current[s]={};all_candidates[s]={}
        truth[s]={k:r['bounding_boxes'] for k,r in frames.items()}
        targets={o for group in jobs.values() for sr,n,o,i in group if s==sr}
        for im,r in frames.items():
            named={str(o):None for o in targets};pool={}
            edges={a:r[a] for a in ACTIONS if r[a]}
            proposal=r.get('faster_rcnn_proposals')
            if proposal:
                assert len(proposal)>=8 and all(len(x)==33 for x in proposal[:8])
                for j in range(33):
                    box=tuple(float(proposal[k][j]) for k in (4,5,6,7))
                    if box[0]<0 or box[1]<0 or box[2]<=box[0] or box[3]<=box[1]:continue
                    feature=previous.member(s,'cropped_object_proposals_faster_rcnn_bottlenecks',im,box)
                    score=float(proposal[3][j]);available=feature in members
                    if j+1 in targets:named[str(j+1)]=[score,box,feature if available else None]
                    if not available:
                        counts['missing_original_detector_feature_slots']+=1
                        continue
                    if box not in pool or score>pool[box][0]:
                        pool[box]=(score,box,feature)
                    needed.add(feature)
            current[s][im]=dict(edges=edges,proposals=named)
            all_candidates[s][im]=dict(edges=edges,proposals=[pool[b] for b in sorted(pool)])
            counts['distinct_frame_anon_proposals']+=len(pool)
    write(actor/'test_actor.json',current)
    write(actor/'unnamed_views.json',all_candidates)
    write(scorer/'evaluation.json',truth)
    dest=actor/'features';dest.mkdir()
    missing=[]
    for n in sorted(needed):
        existing=prior/'features'/n
        if existing.is_file():
            target=dest/n;target.parent.mkdir(exist_ok=True,parents=True);target.hardlink_to(existing)
        else:missing.append(n)
    listfile=work/'needed.txt';listfile.write_text('\n'.join(missing)+'\n')
    if missing:
        folders=sorted({str(Path(n).parent) for n in missing})
        allowed={f'ActiveVisionDataset/{room}/cropped_object_proposals_faster_rcnn_bottlenecks/0' for room in test_scenes}
        assert set(folders)<=allowed
        # Match the three detector-only directories instead of comparing every archive member
        # to tens of thousands of individual paths. The actor still receives only issued views.
        patterns=[folder+'/*.npy' for folder in folders]
        subprocess.run(['tar','-xzf',str(archive.resolve()),'-C',str(dest.resolve()),'--no-same-owner',
                        '--no-same-permissions','--wildcards',*patterns],check=True)
    assert all((dest/n).is_file() for n in needed)
    coverage={str(o):[s for s,k in gallery[str(o)]] for o in sorted(set(o for v in jobs.values() for _,_,o,_ in v))}
    assert all(len({home(s) for s in vv})==len(vv) and not prohibited.intersection(home(s) for s in vv) for vv in coverage.values())
    write(work/'source.json',dict(task_counts={g:len(pop) for g,pop in jobs.items()},novel_ids=sorted(novel),
          test_scenes=test_scenes,source_counts=counts,archive_sha256=index['archive_sha256'],external_gallery_homes=coverage,
          original_threshold_sha256=sha256((prior/'fit.json').read_bytes()).hexdigest(),calibration_cases=len(training),
          source_frames=sum(len(v) for v in current.values()),original_feature_members=len(needed)))
    print((work/'source.json').read_text(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('native','repo','prior','archive','work'):parser.add_argument(name,type=Path)
    a=parser.parse_args();prepare(a.native,a.repo,a.prior,a.archive,a.work)
