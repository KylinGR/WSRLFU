"""Pose-only upper bound on additional disjoint windows, using earliest-finish interval packing."""
from pathlib import Path
import argparse,json,tarfile
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent

def inspect(tar,geometry,previous):
    unavailable=defaultdict(set);earlier_reads=defaultdict(set)
    for job in geometry['jobs']:
        unavailable[str(Path(job['source_meta']).with_suffix(''))].update(range(job['start'],job['end']+1))
    for g in previous['groups']:
        earlier_reads[g['recording']].add(g['block'])
    meta={};images=set();labels=set()
    with tarfile.open(tar,'r:') as src:
        for m in src:
            if not m.isfile():continue
            name=Path(m.name)
            if name.name.endswith('_labelled.txt'):
                meta[str(name.with_suffix(''))]=src.extractfile(m).read().decode()
            elif name.name.endswith('_intensity.png'):images.add(str(name.parent/name.name.split('_')[0]))
            elif name.name.endswith('_labels.txt'):labels.add(str(name.parent/name.name.split('_')[0]))
    out={k:Counter() for k in ['unused_physical_intervals','unused_plus_fresh_pixels']};groups={k:Counter() for k in out}
    home_names=['alma','anto','pare','rx2','sarmis']
    for seq,txt in sorted(meta.items()):
        name=Path(seq); home=name.parent.name.split('-')[0]
        if home not in home_names:continue
        front,left,right=(1,3,2) if home=='sarmis' else (4,3,1)
        packets=defaultdict(dict)
        for line in txt.splitlines():
            f=line.split()
            if len(f)!=9 or not f[1].startswith('RGBD_'):continue
            i=int(f[0]);sensor=int(f[1].split('_')[1]);key=str(name/str(i))
            packets[(i-1)//4][sensor]=(int(f[8]),float(f[2]),float(f[3]),key in images and key in labels)
        rows=[(i,d) for i,d in sorted(packets.items()) if front in d]
        if not rows:continue
        key=np.array([i for i,d in rows]);t=np.array([d[front][0] for i,d in rows])
        xy=np.array([d[front][1:3] for i,d in rows]);ok=np.array([all(k in d and d[k][3] for k in [front,left,right]) and max(d[k][0] for k in [front,left,right])-min(d[k][0] for k in [front,left,right])<=1500000 for i,d in rows])
        old=unavailable[seq];used=earlier_reads[seq]
        last_physical=last_sensor=-1
        for j in range(len(rows)):
            if key[j] in old or not ok[j]:continue
            allowed=[];fresh=[]
            for i in range(j-1,-1,-1):
                if t[i+1]<=t[i] or t[i+1]-t[i]>15000000 or t[j]-t[i]>600000000 or np.linalg.norm(xy[i+1]-xy[i])>.25:break
                if any(z in old for z in range(key[i],key[i+1]+1)):break
                if not ok[i] or np.linalg.norm(xy[j]-xy[i])<.45:continue
                if i>last_physical:allowed.append(i)
                if i>last_sensor and key[i] not in used and key[j] not in used:fresh.append(i)
            if allowed:
                last_physical=j;out['unused_physical_intervals'][home]+=1;groups['unused_physical_intervals'][seq]+=1
            if fresh:
                last_sensor=j;out['unused_plus_fresh_pixels'][home]+=1;groups['unused_plus_fresh_pixels'][seq]+=1
    totals={k:dict(training_windows=sum(v[h] for h in home_names[:2]),heldout_windows=sum(v[h] for h in home_names[2:]),heldout_recordings=sum(any(Path(s).parent.name.split('-')[0]==home for home in home_names[2:]) for s in groups[k]),heldout_homes=sum(bool(v[h]) for h in home_names[2:]),per_house_anonymous=[v[h] for h in home_names]) for k,v in out.items()}
    return dict(source_metadata_recordings=len(meta),previous_occupied_route_intervals=len(geometry['jobs']),prior_camera_quartets=len(previous['groups']),levels=totals,received_no_new_sensor_pixels=True,registered_next_study_feasible=totals['unused_plus_fresh_pixels']['heldout_windows']>=40 and totals['unused_plus_fresh_pixels']['heldout_recordings']>=10 and totals['unused_plus_fresh_pixels']['heldout_homes']==3 and totals['unused_plus_fresh_pixels']['training_windows']>0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source_tar',type=Path);a=p.parse_args()
    old=json.loads((HERE.parent/'active_vision_patrol/geometry.json').read_bytes());previous=json.loads((HERE.parent/'robot_home_rgb/selected_quartets.json').read_bytes())
    result=inspect(a.source_tar,old,previous)
    (HERE/'freshness.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
