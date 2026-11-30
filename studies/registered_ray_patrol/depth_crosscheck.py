"""Verify registered ray changes in a separate RealSense D435i metric depth imager."""
import argparse,bz2,gzip,hashlib,itertools,json,struct,zipfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import source
from register import ROOT,load,queries,pose

def channels(m):
    s=BytesIO(source.get(m['tar'],m['data'],4200));s.readline();h,_=source.record(s);b=source.num(h['index_pos'])
    data=source.get(m['tar'],m['data']+b,m['size']-b);assert hashlib.sha256(data).hexdigest()==m['footer_sha256'];s=BytesIO(data)
    want={int(k):v['name'] for k,v in m['channels'].items() if v['name'] in ['/d400/depth/image_raw','/d400/depth/camera_info']};bypos={c['pos']:c for c in m['chunks']};imgs=[];infos=[]
    while s.tell()<len(data):
        h,n=source.record(s);p=s.read(n)
        if source.num(h['op'])!=6:continue
        counts=dict(struct.iter_unpack('<II',p));names={want[x] for x in counts if x in want}
        c=bypos[source.num(h['chunk_pos'])]
        if '/d400/depth/image_raw' in names:imgs.append(c)
        if '/d400/depth/camera_info' in names:infos.append(c)
    return imgs,infos

def contents(m,c):
    raw=source.get(m['tar'],m['data']+c['pos'],c['size']);s=BytesIO(raw);h,n=source.record(s);buf=s.read(n);data=bz2.decompress(buf) if h['compression']==b'bz2' else buf;s=BytesIO(data);cal=[];frames=[]
    while s.tell()<len(data):
        h,n=source.record(s);body=s.read(n)
        if source.num(h['op'])!=2:continue
        name=m['channels'][str(source.num(h['conn']))]['name']
        if name not in ['/d400/depth/image_raw','/d400/depth/camera_info']:continue
        _,t,frame,i=source.msg_header(body)
        # The author's writer aliases the aligned-image ROS header onto the raw-image message.
        assert frame=='d400_depth' if name.endswith('camera_info') else frame in ('d400_depth','d400_color'),frame
        height,width,ntext=struct.unpack_from('<III',body,i);i+=12;text=body[i:i+ntext].decode();i+=ntext
        if name.endswith('/camera_info'):
            ncoeff=struct.unpack_from('<I',body,i)[0];coeff=struct.unpack_from('<'+'d'*ncoeff,body,i+4);K=np.array(struct.unpack_from('<9d',body,i+4+8*ncoeff)).reshape(3,3)
            assert text in ('plumb_bob','rational_polynomial','Brown Conrady'),text
            cal.append((height,width,K,np.array(coeff)))
        elif name.endswith('/image_raw'):
            big,step,nbyte=struct.unpack_from('<BII',body,i);i+=9
            assert text in ('16UC1','mono16') and step==width*2 and nbyte==width*height*2
            dep=np.frombuffer(body[i:i+nbyte],dtype='>u2' if big else '<u2').reshape(height,width)
            frames.append((t,dep,hashlib.sha256(body).hexdigest()))
    return cal,frames

def extrinsic(cache,name,reg):
    raw=json.loads(gzip.decompress((cache/'chunks'/name/(str(reg[name]['static'])+'.json.gz')).read_bytes()))
    def mat(a,b):
        v=next(x[2] for x in raw['transforms'] if x[:2]==[a,b]);T=np.eye(4);T[:3,:3]=Rotation.from_quat(v[3:]).as_matrix();T[:3,3]=v[:3];return T
    return mat('base_link','d400_color')@mat('d400_color','d400_depth')

def project(q,t,poses,ext,cal):
    p=pose(np.array([t]),poses)
    if p is None:return None
    xyz,rotation=p;Tb=np.eye(4);Tb[:3,:3]=rotation.as_matrix()[0];Tb[:3,3]=xyz[0];T=Tb@ext;xyz=T[:3,:3].T@(q-T[:3,3])
    if not .55<=xyz[2]<=5.5:return None
    h,w,K,D=cal;uv=cv2.projectPoints(xyz[None,:],np.zeros(3),np.zeros(3),K,D)[0].ravel()
    if not (10<=uv[0]<w-10 and 10<=uv[1]<h-10):return None
    return uv,xyz,T[:3,3]
def classify(pr,fr,cal):
    uv,q,o=pr;u,v=np.rint(uv).astype(int);c=np.array([[j,k] for k in range(v-2,v+3) for j in range(u-2,u+3)]);r=fr[1][c[:,1],c[:,0]]*.001
    _,_,K,D=cal;norm=cv2.undistortPoints(c.astype(float)[:,None,:],K,D).reshape(-1,2);dirs=np.c_[norm,np.ones(len(norm))]
    hits=(r>0)&(np.linalg.norm(dirs*r[:,None]-q,axis=1)<=.13);through=(r>=q[2]+.30)&(np.linalg.norm(np.cross(q,dirs),axis=1)/np.linalg.norm(dirs,axis=1)<=.08)
    return dict(receipt=int(hits.sum()>=13)-int(through.sum()>=13),support=int(hits.sum()),through=int(through.sum()),valid=int((r>0).sum()),source_sha256=fr[2])

def run(cache):
    rows=json.loads((ROOT/'measurements.json').read_text());p=json.loads((ROOT/'perturbations.json').read_text());cases=[r for r in p['checks'] if r['all_six'] and r['all_margins']];z=zipfile.ZipFile(cache/'truth.zip');reg=json.loads((cache/'sampling.json').read_text());out=[]
    for case in cases:
        target=case['visit'];old=target.split('-')[0]+'-1';goal=next(r for r in rows if r['visit']==target and r['query']==case['query'])
        archive,_=load(cache,old,reg[old],z);q=queries(archive)[case['query']]['x'];record=dict(visit=target,query=case['query'],phases={})
        for name in [old,target]:
            stations,_=load(cache,name,reg[name],z);m=json.loads((cache/'indices'/(name+'.json')).read_text());imgs,infos=channels(m);cal=contents(m,infos[0])[0][0];ext=extrinsic(cache,name,reg);poses=np.loadtxt(z.open('per-sequence/'+name+'/groundtruth.txt'))
            assert np.all(np.diff(poses[:,0])>0)
            e,l=[a['station'] for a in goal['menu']]
            selected=set([a['archive'] for a in goal['menu']] if name==old else [e,l])
            group={i:s for i,s in stations.items() if i in selected or (i%2 and (name==old or stations[e]['t']-8<=s['t']<=stations[l]['t']+8))}
            # Chunk interval may contain multiple native frames; include neighboring chunks then nearest actual depth timestamp.
            options={i:s for i,s in group.items() if project(q,s['t'],poses,ext,cal) is not None}
            jobs={c['pos']:c for c in imgs if any(c['a']-.085<=s['t']<=c['b']+.085 for s in options.values())}
            with ThreadPoolExecutor(max_workers=20) as ex:
                all_frames=[f for _,frames in ex.map(lambda c:contents(m,c),jobs.values()) for f in frames]
            seen=[];votes=[];used=set();phase=dict(candidate_stations=len(group),inside_nominal_fov=len(options),audit_stations=[],paid_stations=[])
            for i,s in options.items():
                near=[x for x in all_frames if abs(x[0]-s['t'])<=.08]
                if not near:continue
                f=min(near,key=lambda x:abs(x[0]-s['t']));pr=project(q,f[0],poses,ext,cal)
                if pr is None:continue
                assert f[2] not in used;used.add(f[2]);v=classify(pr,f,cal);v.update(station=i,dt_s=abs(f[0]-s['t']))
                if i in selected:phase['paid_stations'].append(v)
                else:
                    phase['audit_stations'].append(v)
                    if v['receipt']:votes.append((v['receipt'],pr[2]))
            signs={a for a,_ in votes};answer=0
            if len(signs)==1 and any(np.linalg.norm(u[1][:2]-v[1][:2])>=.25 for u,v in itertools.combinations(votes,2)):answer=votes[0][0]
            phase['reference']=answer;phase['laser_reference']=goal['old' if name==old else 'current'][0];phase['image_shape']=list(cal[:2]);phase['distortion']=cal[-1].tolist();record['phases'][name]=phase
        out.append(record)
    source.write(ROOT/'depth_crosscheck.json',dict(cases=out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);run(p.parse_args().cache)
