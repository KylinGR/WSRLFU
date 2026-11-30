"""Independently validate the original equality gate, clustering and confidence intervals."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
r=json.loads((H/'results.json').read_bytes());methods=r['methods'];f=methods['full'];mission=sorted(f['missions'])
ix=np.random.default_rng(189270001).integers(len(mission),size=(20000,len(mission)))
for name,a,b in [('ordered','separate_ordered','shared_ordered'),('adaptive','separate_adaptive','shared_adaptive'),('full','full','shared_adaptive')]:
    a=methods[a]['missions'];b=methods[b]['missions']
    delta=np.array([(a[m]['cold_all']-b[m]['cold_all'])/a[m]['jobs'] for m in mission]);expected=[float(delta.mean()),*np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()]
    assert expected==r['comparisons'][name]
for name,method in methods.items():
    matches=[(x[2]==y[2],x[2:4]==y[2:4]) for x,y in zip(method['transcripts'],f['transcripts'])]
    assert dict(zip(['matched_root','matched_path'],map(int,np.sum(matches,axis=0))))==r['full_matches'][name]
passed=(all(r['full_matches'][n]['matched_path']==len(f['transcripts']) for n in methods if n not in ('fixed','midpoint')) and methods['shared_adaptive']['generic_all_agree'] and r['comparisons']['ordered'][1]>0)
assert passed==r['gate'] and len(r['missing'])==7
print('Primary paired estimates, intervals and stopping gate agree.')
