"""Reopen original tested missions, not the derived availability table, to check every issued report."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import zarr

p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('decisions',type=Path);p.add_argument('output',type=Path)
a=p.parse_args();groups=defaultdict(list)
for r in json.loads(a.decisions.read_bytes()):groups[r['m']].append(r)
count=0;above=0
for m,rows in groups.items():
    src=a.cache/'decoded'/m
    pt=zarr.open_group(str(src/'prism_position'),mode='r');cmd=zarr.open_group(str(src/'anymal_command_twist'),mode='r')
    times=pt['timestamp'][:];coords=pt['point'][:]
    cs=cmd['timestamp'][:];cv=cmd['linear'][:];origin=cs[np.flatnonzero(np.isfinite(cs)&np.isfinite(cv).all(axis=1))[0]]+1
    for r in rows:
        if r['source'] is None:continue
        i,j,sign=r['source']
        start=origin+4*r['j']+(1 if r['slot']==1 else 2.5)
        assert r['slot'] in (1,2) and j>i and 0<=start-times[i]<=.20 and 0<=start+1-times[j]<=.20
        assert (np.linalg.norm(coords[i]-coords[j])>=.30)==bool(sign)
        count+=1;above+=sign
out={'issued_checked_directly_on_original_leica_samples':count,'above_point_30_m':above,'distinct_scored_missions':len(groups)}
a.output.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(out)
