from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,urllib.request
import numpy as np
P=Path(__file__).resolve().parent
V=P.parents[1]/'field_visibility'
sys.path.insert(0,str(V/'deps'))
import h5py
BASE='https://m3ed-dist.s3.us-west-2.amazonaws.com/processed'
NAMES=('spot_indoor_stairs','spot_indoor_stairwell','spot_indoor_building_loop')
def url(name,suffix):return f'{BASE}/{name}/{name}_{suffix}'
def sha(b):return hashlib.sha256(b).hexdigest()
def sample(s):
    fn=P/'source'/f'{s}_pose_gt.h5';fn.parent.mkdir(exist_ok=True)
    if not fn.exists():fn.write_bytes(urllib.request.urlopen(url(s,'pose_gt.h5'),timeout=30).read())
    with h5py.File(fn) as h:
        T=np.linalg.inv(h['Ln_T_L0'][:]);ts=h['ts'][:].astype(float)*1.e-6
    t=ts-ts[0];xyz=T[:,:3,3];a=int(np.searchsorted(t,3.0));dist=np.linalg.norm(xyz-xyz[a],axis=1);z=xyz[:,2]-xyz[a,2]
    assert np.diff(t).min()>0
    def first(start,dwell,flag,high=False):
        for i in range(start,len(t)):
            finish=int(np.searchsorted(t,t[i]+dwell))
            if finish>=len(t):break
            ids=slice(i,finish+1)
            if flag[ids].all() and np.max(np.diff(t[ids]))<=.2 and (not high or np.ptp(z[ids])<=.2):return finish
    events=[];start=a+1
    while True:
        high=first(start,1.5,z>=3.3,True)
        if high is None:break
        low=first(high+1,1.,(dist<=1.5)&(abs(z)<=.35))
        events.append(dict(high=high,low=low))
        if low is None:break
        start=low+1
    allids=[int(np.searchsorted(t,t[a]-s,side='right'))-1 for s in (.8,.4)]+[a]
    allids += [i for e in events for i in (e['high'],e['low']) if i is not None]
    return dict(sha256=sha(fn.read_bytes()),n=len(xyz),duration=t[-1],max_gap=float(np.diff(t).max()),z_span=float(np.ptp(xyz[:,2])),end_offset=(xyz[-1]-xyz[0]).tolist(),early=a,refs=allids[:2],events=events,
                snapshots={i:dict(t=float(t[i]),xyz=xyz[i].tolist(),height_relative=float(z[i]),distance_to_anchor=float(dist[i])) for i in allids})
if __name__=='__main__':
    assert not (P/'freeze.json').exists()
    r={s:sample(s) for s in NAMES};(P/'registry.json').write_text(json.dumps(r,indent=2)+'\n')
    (P/'freeze.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),hashes={s:sha((P/s).read_bytes()) for s in ('registry.json','registry.py','PROTOCOL.md')}),indent=2)+'\n')
    for s,x in r.items():print(s,x['events'],[(i,round(v['t'],1),round(v['height_relative'],2)) for i,v in x['snapshots'].items()])
