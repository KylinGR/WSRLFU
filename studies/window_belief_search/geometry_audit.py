"""Locate each pre-release camera, parked freight and the two witness meshes in the prescribed physical envelope."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    xy=defaultdict(list);n=Counter();bad=[];support=defaultdict(list);sub=defaultdict(list)
    for p in sorted((HERE/'test_raw').glob('*/*/*/episode.json')):
        r=json.loads(p.read_bytes());k=r['config']['i']%3;name=r['executor'];lead=int(r['config']['lead']);t=r['config']['cargo']
        for v in r['receipts']:
            if not v['turned']:continue
            kind=v['kind'];xyz=v['camera_xyz'];rail=v['rail'];time=v['time']-r['decision']
            if kind in ('initial','front','side'):
                x,y,z=xyz;x+=1.08
                valid=(-.6<=x<=.75 and y<=.8 and 0<=z<=1.20) if kind=='initial' else (x>=.74 and y<2.975 and z>=0.)
                n['early_camera_within_shed_bound']+=int(valid and abs(rail-1.68)<.1 and time<lead and sum(v['source_pixels'][:2])==0);n['early']+=1
                if not valid:bad.append([str(p),kind,xyz])
                xy[kind].append([*xyz,time,rail])
            if kind=='cargo':support[(k,name,lead,t)].append(v['source_pixels'][t])
        if name in ('s_wait','s_descend','pass','wait','descend','s_pass'):sub[(lead,name)].append(r['time']-r['decision'])
        n['completed']+=int(r['completed']);n['episodes']+=1
        with np.load(p.parent/'motion.npz') as data:
            tr=data['track'];on=(tr[:,15]>.4)&(tr[:,15]<r['config']['height']-.4)&(tr[:,19]>=1)&(tr[:,20]>0)
            n['native_loaded_elevator']+=int(on.any())
    levels={k:np.quantile(v,[0,1],axis=0).tolist() for k,v in xy.items()}
    (HERE/'geometry_audit.json').write_text(json.dumps(dict(counts=dict(n),purchased_camera_xyz_seconds_rail_minmax=levels,
          after_root_seconds={str(k):[min(v),sum(v)/len(v),max(v)] for k,v in sub.items()},
          cargo_pixels_by_mode_path_lead_type={str(k):[min(v),sum(v)/len(v),max(v)] for k,v in support.items()},out_of_bounds=bad),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
