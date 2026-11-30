"""Timestamp-only index and a narrowly scoped chronological prism-coordinate oracle."""
from pathlib import Path
from collections import Counter
import hashlib,json,time
import numpy as np
H=Path(__file__).resolve().parent;O=H.parent/'field_receipt_opportunity'
FIT_IDS=('2024-10-01-11-29-55','2024-11-02-17-10-25','2024-11-03-07-52-45','2024-11-04-10-57-34','2024-11-11-12-07-40')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def metadata(root,missions):
    import zarr
    jobs=[];unavailable=[]
    for m in sorted(missions):
        base=root/'decoded'/m;c=base/'anymal_command_twist';q=base/'prism_position'
        if not((c/'.zgroup').exists() and (q/'.zgroup').exists()):unavailable.append(m);continue
        cmd=zarr.open_group(str(c),mode='r');pr=zarr.open_group(str(q),mode='r')
        ct=cmd['timestamp'][:];vel=cmd['linear'][:];ok=np.isfinite(ct)&np.isfinite(vel).all(axis=1);ct,vel=ct[ok],vel[ok]
        pt=pr['timestamp'][:];ids=np.arange(len(pt));ok=np.isfinite(pt);pt,ids=pt[ok],ids[ok]
        if not len(ct) or not len(pt):unavailable.append(m);continue
        assert np.all(np.diff(pt)>=0) and np.all(np.diff(ct)>=0)
        first=np.r_[True,np.diff(pt)>0];pt,ids=pt[first],ids[first]
        def last(s):
            i=int(np.searchsorted(pt,s,'right')-1)
            return (-1,float('inf')) if i<0 else (int(ids[i]),float(s-pt[i]))
        start=ct[0]+1.
        for j in range(int(max(0,np.floor((ct[-1]-3.5-start)/4)+1))):
            t=start+4*j;ix=ct.searchsorted(t,'right')-1
            if ix<0 or t-ct[ix]>.30:continue
            status=int(last(t+.6)[1]<=.2);slots=[]
            for a in (1.,2.5):
                i,u=last(t+a);k,v=last(t+a+1)
                slots.append(f'{m}/{i}/{k}' if max(u,v)<=.2 else None)
            jobs.append(dict(m=m,j=j,age=int(np.searchsorted([.2,1.,2.],last(t)[1],side='left')),speed=int(np.linalg.norm(vel[ix,:2])>=.1),status=status,keys=slots))
    return jobs,unavailable
class Source:
    def __init__(self,base,allowed):
        self.base=base;self.allowed=set(allowed);self.blocks={};self.bytes=0;self.first_read_seconds=0.;self.calls=0
    def get(self,key):
        import zarr
        mission,raw_i,raw_j=key.split('/');assert mission in self.allowed
        i,j=int(raw_i),int(raw_j);base=self.base/'decoded'/mission/'prism_position'/'point';header=json.loads((base/'.zarray').read_bytes());rows=header['chunks'][0]
        assert header['chunks'][1]==3
        def point(index):
            block=index//rows;loc=mission+'/'+str(block)
            if loc not in self.blocks:
                before=time.perf_counter();z=zarr.open_array(str(base),mode='r');self.blocks[loc]=z[block*rows:min(len(z),rows*(block+1)),:];self.first_read_seconds+=time.perf_counter()-before
                self.bytes+=(base/f'{block}.0').stat().st_size
            return self.blocks[loc][index%rows]
        a,b=point(i),point(j);self.calls+=1
        return int(np.linalg.norm(a-b)>=.30) if np.isfinite(a).all() and np.isfinite(b).all() else -1
