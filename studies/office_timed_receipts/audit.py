"""Reclassify every received native laser triplet by beam endpoint geometry."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
RAY=HERE.parent/'registered_ray_patrol'
sys.path.insert(0,str(RAY))
import register


def stats(triple,point):
    votes=[]
    for shot in triple:
        rel=point-shot['o']
        proj=np.sum(rel*shot['d'],axis=1)
        near=np.linalg.norm(rel-proj[:,None]*shot['d'],axis=1)
        tip=shot['o']+shot['r'][:,None]*shot['d']
        dist=np.linalg.norm(tip-point,axis=1)
        flags=[]
        for end,tube in [(.13,.08),(.10,.06),(.16,.10)]:
            yes=int(np.count_nonzero(dist<=end)>=3)
            no=int(np.count_nonzero((near<=tube)&(proj>0)&(shot['r']>=proj+.30))>=3)
            flags.append(yes-no)
        votes.append(flags)
    return [(1 if v.count(1)>=2 and -1 not in v else -1 if v.count(-1)>=2 and 1 not in v else 0) for v in zip(*votes)]


def verify(base,extra):
    load=lambda p:json.loads(p.read_bytes())
    schedule=load(HERE/'schedule.json');records=load(HERE/'receipts.json')
    rows={(r['visit'],r['query'],r['delay']):r for r in records}
    bases={(n['visit'],n['query'],n['delay']):n for n in schedule}
    registry=load(base/'sampling.json');digests=set();checked=0;pair_table={}
    with ZipFile(base/'truth.zip') as z:
        old,_=register.load(base,'office1-1',registry['office1-1'],z)
        target=register.queries(old)
        for visit in sorted({r['visit'] for r in records}):
            stations,config=register.load(base,visit,registry[visit],z)
            xyz=np.loadtxt(z.open('per-sequence/'+visit+'/groundtruth.txt'))
            same=np.diff(xyz[:,0])==0
            inconsistent=np.unique(xyz[1:,0][same & np.any(xyz[1:]!=xyz[:-1],axis=1)])
            xyz=xyz[np.r_[True,~same]&~np.isin(xyz[:,0],inconsistent)]
            native={}
            for loc in [base/'chunks'/visit,extra/visit]:
                for p in loc.glob('*.json.gz'):
                    for scan in json.loads(gzip.decompress(p.read_bytes()))['laser']:
                        native[scan['payload_sha256']]=scan
            for key,r in rows.items():
                if key[0]!=visit or r['status']!='recorded':continue
                times=[];beams=[]
                for h in r['scan_ids']:
                    s=native[h];times.append(s['time']);digests.add(h)
                    beams.append(register.rays(s,xyz,config['laser_extrinsic']))
                assert times[0]<times[1]<times[2] and all(abs(t-(bases[key]['request_time']+off))<=.06 for t,off in zip(times,[-.09,0,.09]))
                assert stats(beams,target[r['query']]['x'])==r['signs']
                assert abs((times[1]-stations[r['station']]['t'])-r['actual_delay'])<1e-9
                checked+=1
    for delay in (4,12):
        current=[r for r in records if r['delay']==delay and r['status']=='recorded']
        values=Counter(); depths=[]; geom=[]
        for r in current:
            p=rows[r['visit'],r['query'],0];a,b=p['signs'][0],r['signs'][0]
            code=('lost' if a and not b else 'gained' if b and not a else 'opposed' if a==-b and a else 'same_signed' if a else 'both_open')
            values[code]+=1
            if r['nearest_adjudicating_depth_seconds'] is not None:depths.append(r['nearest_adjudicating_depth_seconds'])
            geom.append(r['displacement'])
        pair_table[delay]=dict(matched_jobs=len(current),unique_physical_windows=len({(r['visit'],r['station']) for r in current}),visits=len({r['visit'] for r in current}),counts=values,
                               mean_displacement=statistics.mean(geom),median_displacement=statistics.median(geom),
                               median_time_to_nearest_nonzero_regional_depth=statistics.median(depths) if depths else None)
    assert checked==sum(v['status']=='recorded' for v in records) and len(records)==522
    checks=dict(scored_native_triplets=checked,distinct_native_scans=len(digests),all_raw_outcome_checks=checked*3,
                complete_pairs=pair_table,all_decisions=len(records),source_sha256=sha256((HERE/'receipts.json').read_bytes()).hexdigest(),
                schedule_sha256=sha256((HERE/'schedule.json').read_bytes()).hexdigest())
    (HERE/'verification.json').write_text(json.dumps(checks,indent=2,sort_keys=True)+'\n')
    print(checks)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('base',type=Path);p.add_argument('extra',type=Path)
    a=p.parse_args();verify(a.base,a.extra)
