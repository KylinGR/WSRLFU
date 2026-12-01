"""Apply the publisher's two exact naming functions to the same entire XML training corpus."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

REV='9f508a1f6c360a0f5f7b00bc5abbb30492954e13'


def load_module(path,key):
    spec=importlib.util.spec_from_file_location(key,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def selected(prevalence,n):
    eligible=[c for c,k in prevalence.items() if .1<=k/n<=.9]
    return sorted(eligible,key=lambda c:hashlib.sha256(f'fresh-msproc-active-v0.1::vocabulary::{c}'.encode()).hexdigest())


def compare(a):
    assert subprocess.check_output(['git','-C',a.repo,'rev-parse','HEAD'],text=True).strip()==REV
    base=a.repo/'scripts/prepare_procthor';train=load_module(base/'build_training_inventory.py','training')
    render=load_module(base/'render_prepared_scenes.py','rendering')
    manifest=json.loads(a.manifest.read_bytes());frozen=json.loads(a.original.read_bytes());rows=manifest['splits']['train']
    train_sets=[];render_sets=[];counts=[Counter(),Counter()];all_names=[Counter(),Counter()];raw=0;examples={}
    for row in rows:
        path=a.xml/row['scene_relpath'];root=ET.parse(path).getroot();by_func=[set(),set()]
        for body in root.iter('body'):
            v=body.attrib.get('name','');raw+=1
            z=[train.normalize_body_name(v),render.normalize_body_name(v)]
            if z[0] in frozen['vocabulary']:examples[z[0]]=[v,z[1]]
            for i,label in enumerate(z):
                if label:by_func[i].add(label);all_names[i][label]+=1
        train_sets.append(by_func[0]);render_sets.append(by_func[1])
        for i,st in enumerate(by_func):counts[i].update(st)
    assert len(rows)==256 and frozen['valid_scenes']==len(rows) and counts[0]==frozen['prevalence']
    old,new=[selected(c,len(rows)) for c in counts]
    assert frozen['vocabulary']==old[:24]
    assert all(re.fullmatch('[a-z0-9]+',z) for z in all_names[1])
    payload=dict(frozen,prevalence=dict(sorted(counts[1].items())),eligible_categories=new,vocabulary=new[:24],scenes=[
      dict(scene_id=row['scene_id'],categories=sorted(z)) for row,z in zip(rows,render_sets)],raw_examples={})
    a.adapted.write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')
    stats=dict(training_scenes=len(rows),raw_bodies=raw,distinct_labels=[len(c) for c in counts],
               eligible_labels=[len(old),len(new)],native_training_names=old[:24],adapted_training_names=new[:24],
               author_selected_names_outside_renderer_output_alphabet=sum(not bool(re.fullmatch('[a-z0-9]+',s)) for s in old[:24]),
               training_native_selected_intersect_actual_training_renderer=sorted(set(old[:24]) & set(counts[1])),
               training_adapter_selected_intersect_actual_training_renderer=sorted(set(new[:24]) & set(counts[1])),
               training_scenes_with_native_match=sum(bool(s&set(old[:24])) for s in render_sets),
               training_scenes_with_adapted_match=sum(bool(s&set(new[:24])) for s in render_sets),
               selected_name_examples={x:examples[x] for x in old[:3]},
               native_training_selected_sha256=hashlib.sha256(a.original.read_bytes()).hexdigest(),
               source_commit=REV)
    a.out.write_text(json.dumps(stats,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('repo','manifest','xml','original','adapted','out'):p.add_argument(key,type=Path)
    compare(p.parse_args())
