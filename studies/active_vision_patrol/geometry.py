"""Extract unidirectional physical runs from native camera poses, without opening RGB or labels."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,hashlib,json,math,tarfile
import numpy as np

H=Path(__file__).resolve().parent
HOMES=('alma','anto','pare','rx2','sarmis')
TRAIN=HOMES[:2]

def build(tar):
    offsets={};metadata={}; stats={}
    with tarfile.open(tar,'r:') as ar:
        for m in ar:
            if not m.isfile():continue
            p=Path(m.name);key=str(p.parent/p.name.split('_')[0])
            if p.name.endswith('_intensity.png'):offsets.setdefault(key,{})['im']=[m.offset_data,m.size]
            elif p.name.endswith('_labels.txt'):offsets.setdefault(key,{})['gold']=[m.offset_data,m.size]
            elif p.name.endswith('_labelled.txt'):metadata[str(p)]=ar.extractfile(m).read().decode()
    jobs=[]
    for fn,txt in sorted(metadata.items()):
        p=Path(fn);home=p.parent.name.split('-')[0]
        if home not in HOMES:continue
        cam=([4,2,1,3] if home=='sarmis' else [2,1,4,3])
        front=cam[2]; left=cam[3]; right=cam[1]
        groups=defaultdict(dict)
        for l in txt.splitlines():
            if l.startswith('#') or not l.strip():continue
            f=l.split()
            if len(f)!=9 or not f[1].startswith('RGBD_'):continue
            oid=int(f[0]); key=str(p.with_suffix('')/str(oid)); b=offsets.get(key,{})
            d=int(f[1].split('_')[1]);groups[(oid-1)//4][d]=dict(id=oid,t=int(f[8]),pose=list(map(float,f[2:8])),**b)
        packets=[]
        for k,v in sorted(groups.items()):
            if front not in v:continue
            good=all(d in v and 'im' in v[d] and 'gold' in v[d] for d in (left,right,front))
            good=good and max(v[d]['t'] for d in (left,right,front))-min(v[d]['t'] for d in (left,right,front))<=1500000
            packets.append((k,v,good))
        if not packets:continue
        xy=np.array([v[front]['pose'][:2] for _,v,_ in packets])
        ts=np.array([v[front]['t'] for _,v,_ in packets],dtype='int64')
        good=np.array([g for _,_,g in packets]); n=len(good)
        steps=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        ds=np.insert(np.cumsum(steps),0,0)
        counter=Counter(all_packets=n,usable_camera_packets=int(good.sum()))
        i=0
        while i<n:
            if not good[i]:i+=1;continue
            dist=np.linalg.norm(xy-xy[i],axis=1)
            options=np.flatnonzero(good & (np.arange(n)>i) & (dist>=.45))
            if not len(options):counter['insufficient_forward_displacement']+=1;break
            j=int(options[0]); delta=np.diff(ts[i:j+1])/1e7
            if (ts[j]-ts[i])/1e7>60 or any(delta<=0) or max(delta)>1.5 or max(steps[i:j])>.25:
                counter['gap_or_time']+=1;i+=1;continue
            a,views,_=packets[i];b,end,_=packets[j]
            route=Path(fn).parent.name+'/'+Path(fn).stem
            nidx=counter['selected'];counter['selected']+=1
            jobs.append(dict(id=f'{route}/{a}-{b}',home=home,room=p.stem,sequence=route,
                source_meta=fn,start=a,end=b,net_m=float(dist[j]),path_m=float(ds[j]-ds[i]),
                source_s=float((ts[j]-ts[i])/1e7),quartets=len(delta)+1,
                poses=[(int(xx),float(v[front]['pose'][0]),float(v[front]['pose'][1]),float(v[front]['pose'][3]),v[front]['t']) for xx,v,g in packets[i:j+1]],
                views={k:v for k,v in [('F',views[front]),('L',views[left]),('R',views[right]),('M',end[front])]}))
            i=j+1 # no shared endpoints or overlapping source trajectories
        stats[fn]=dict(counter)
    return dict(geometry_only=True,jobs=jobs,recordings=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    j=build(a.tar)
    a.out.write_text(json.dumps(j,separators=(',',':'))+'\n')
    print(Counter(x['home'] for x in j['jobs']),len(j['recordings']))
