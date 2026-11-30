"""Reduce native survey observations to time-causal public job entries."""
import argparse, json
from pathlib import Path
import numpy as np


def reduce(source):
    import zarr
    summaries=[]
    catalog=json.loads((Path(__file__).parent/'catalog.json').read_text())
    labels={r['id']:r['name'] for r in catalog}
    jobs=[]
    for mission,name in labels.items():
        base=source/'decoded'/mission
        if not all((base/k/'.zgroup').exists() for k in ['anymal_command_twist','prism_position']):
            summaries.append(dict(id=mission,name=name,state='missing source topic'));continue
        cmd=zarr.open_group(str(base/'anymal_command_twist'),mode='r')
        prism=zarr.open_group(str(base/'prism_position'),mode='r')
        ct,vel=cmd['timestamp'][:],cmd['linear'][:]
        pt,xyz=prism['timestamp'][:],prism['point'][:]
        valid=np.isfinite(ct) & np.isfinite(vel).all(axis=1)
        ct,vel=ct[valid],vel[valid]
        pi=np.arange(len(pt))
        valid=np.isfinite(pt) & np.isfinite(xyz).all(axis=1)
        pt,xyz,pi=pt[valid],xyz[valid],pi[valid]
        assert np.all(np.diff(pt)>=0) and np.all(np.diff(ct)>=0)
        if len(pt):
            fresh=np.r_[True,np.diff(pt)>0]
            pt,xyz,pi=pt[fresh],xyz[fresh],pi[fresh]
        if not len(ct) or not len(pt):
            summaries.append(dict(id=mission,name=name,state='empty source topic'));continue
        def last(t):
            z=np.searchsorted(pt,t,side='right')-1
            return (None,float('inf')) if z<0 else (int(z),float(t-pt[z]))
        num=0
        price_clock=ct[0]+1
        for j in range(int(max(0, np.floor((ct[-1]-3.5-price_clock)/4)+1))):
            t=price_clock+4*j
            ci=np.searchsorted(ct,t,side='right')-1
            if ci<0 or t-ct[ci]>.30:continue
            _,age=last(t);ab=int(np.searchsorted([.2,1.,2.],age,side='left'))
            bit=int(last(t+.6)[1]<=.2)
            fast=int(np.linalg.norm(vel[ci,:2])>=.1)
            slots=[]
            for d in [1.,2.5]:
                a,aa=last(t+d);b,bb=last(t+d+1)
                if max(aa,bb)>.2:
                    slots.append(None);continue
                assert a<b and pi[a]!=pi[b]
                dist=float(np.linalg.norm(xyz[a]-xyz[b]))
                slots.append([int(pi[a]),int(pi[b]),int(dist>=.30)])
            jobs.append(dict(m=mission,j=j,age=ab,speed=fast,preview=bit,slots=slots));num+=1
        summaries.append(dict(id=mission,name=name,state='scored',workorders=num))
    return dict(missions=summaries,jobs=jobs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(reduce(args.source),sort_keys=True,separators=(',',':'))+'\n')
