"""Independently reconstruct the near-axis depth predicates and their regional agreement offline."""
import bz2
from collections import defaultdict,Counter
from io import BytesIO
from itertools import combinations
import argparse,hashlib,json,struct,sys,zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent;PRIOR=ROOT.parent/'registered_ray_patrol';sys.path.insert(0,str(PRIOR))
import source
from register import load,queries,pose
from depth_crosscheck import extrinsic

def unpack(m,ranges):
    frames={};cal=None
    for c in m['chunks']:
        f=ranges/f"{m['tar']}.{m['data']+c['pos']}.{c['size']}.bin"
        if not f.exists():continue
        stream=BytesIO(f.read_bytes());h,n=source.record(stream);dat=stream.read(n)
        if h['compression']==b'bz2':dat=bz2.decompress(dat)
        else:assert h['compression']==b'none'
        rd=BytesIO(dat)
        while rd.tell()<len(dat):
            h,n=source.record(rd);b=rd.read(n)
            if source.num(h['op'])!=2:continue
            name=m['channels'][str(source.num(h['conn']))]['name']
            if name not in ('/d400/depth/image_raw','/d400/depth/camera_info'):continue
            seq,stamp,frame,i=source.msg_header(b);height,width,tlen=struct.unpack_from('<III',b,i);i+=12+tlen
            if name.endswith('camera_info'):
                nd=struct.unpack_from('<I',b,i)[0];d=np.frombuffer(b,dtype='<f8',offset=i+4,count=nd);assert np.all(d==0)
                k=np.frombuffer(b,dtype='<f8',offset=i+4+8*nd,count=9).reshape(3,3);assert k[0,1]==0 and k[1,0]==0
                if cal is not None:assert np.array_equal(k,cal)
                cal=k.copy();continue
            endian,step,length=struct.unpack_from('<BII',b,i);assert not endian and length==2*width*height
            frames[hashlib.sha256(b).hexdigest()]=(stamp,np.frombuffer(b,dtype='<u2',offset=i+9,count=width*height).reshape(height,width))
    return frames,cal

def check(base,ranges):
    d=json.loads((ROOT/'observations.json').read_text()); reg=json.loads((base/'sampling.json').read_text()); z=zipfile.ZipFile(base/'truth.zip');old,_=load(base,'office1-1',reg['office1-1'],z);qs=queries(old); checks=Counter(); traces={};allframes=set()
    for name in sorted({r['visit'] for r in d['rows']}):
        mm=json.loads((base/'indices'/(name+'.json')).read_text());frames,k=unpack(mm,ranges);assert k is not None;R0=extrinsic(base,name,reg);poses=np.loadtxt(z.open('per-sequence/'+name+'/groundtruth.txt'));stats=Counter();stations,_=load(base,name,reg[name],z)
        for r in [x for x in d['rows'] if x['visit']==name]:
            q=qs[r['query']]['x'];origins=defaultdict(list)
            for part in ('paid','audit'):
                for x in r[part]:
                    if x['status']!='measured':continue
                    t,image=frames[x['source_sha256']];allframes.add(x['source_sha256']);assert x['time']==t and abs(stations[x['station']]['t']-t)<=.08
                    assert all(abs(tf-t)>1e-12 or hf==x['source_sha256'] for hf,(tf,_) in frames.items())
                    target=stations[x['station']]['t'];assert abs(target-t)<=min(abs(target-other_t) for other_t,_ in frames.values())+1e-10
                    (tr,ori)=pose(np.array([t]),poses);R=ori.as_matrix()[0];o=tr[0]+R@R0[:3,3];qt=R0[:3,:3].T@(R.T@(q-o));assert np.max(abs(o-x['origin']))<1e-10
                    px=int(np.round(k[0,0]*qt[0]/qt[2]+k[0,2]));py=int(np.round(k[1,1]*qt[1]/qt[2]+k[1,2]));hit=through=valid=0
                    for y in range(py-2,py+3):
                        for u in range(px-2,px+3):
                            depth=float(image[y,u])*1.e-3
                            ray=np.array([(u-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],1.]);valid+=int(depth>0); hit+=int(depth>0 and np.linalg.norm(qt-depth*ray)<=.13)
                            toward=ray@qt/(ray@ray)*ray
                            through+=int(depth>=qt[2]+.3 and np.linalg.norm(toward-qt)<=.08)
                    s=int(hit>=13)-int(through>=13);assert (s,hit,through,valid)==(x['sign'],x['hit_pixels'],x['through_pixels'],x['valid_pixels'])
                    if s and part=='audit':origins[s].append(o)
                    stats['distinct_target_station_measurements_reproduced']+=1
            maxgap={s:max((np.linalg.norm(a[:2]-b[:2]) for a,b in combinations(v,2)),default=0.) for s,v in origins.items()};agreed=next(iter(maxgap)) if len(maxgap)==1 and max(maxgap.values())>=.25 else 0
            assert agreed==r['regional'];assert r['strict']==[agreed if x['sign']==agreed else 0 for x in r['paid']];stats['both_criteria_rows_verified']+=1
        checks.update(stats);traces[name]=stats
    out=dict(totals=checks,visits=traces,native_distinct_depth_frames_reclassified=len(allframes),results_sha256=hashlib.sha256((ROOT/'results.json').read_bytes()).hexdigest());(ROOT/'verification.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps(out['totals']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('ranges',type=Path);a=p.parse_args();check(a.base,a.ranges)
