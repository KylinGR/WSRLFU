"""Deskew native rays, solve receipts at registered historical query points, and retain unknowns."""
from pathlib import Path
import argparse, gzip, hashlib, itertools, json, zipfile
import numpy as np
from scipy.spatial.transform import Rotation
from source import write

ROOT=Path(__file__).resolve().parent
MARGINS=[(.13,.08),(.10,.06),(.16,.10)]

def pose(t,poses):
    i=np.clip(np.searchsorted(poses[:,0],t),1,len(poses)-1)
    x=poses[i-1];y=poses[i];dt=y[:,0]-x[:,0]
    if np.any(dt>.35) or np.any(t<poses[0,0]) or np.any(t>poses[-1,0]):return None
    f=(t-x[:,0])/dt
    xyz=x[:,1:4]*(1-f[:,None])+y[:,1:4]*f[:,None]
    # Shortest-arc interpolation. Analytic SLERP except for nearly identical quaternions.
    qa=x[:,4:8];qb=y[:,4:8].copy()
    qa=qa/np.linalg.norm(qa,axis=1)[:,None];qb/=np.linalg.norm(qb,axis=1)[:,None]
    dot=(qa*qb).sum(axis=1);qb[dot<0]*=-1;theta=np.arccos(np.clip(abs(dot),0,1))
    den=np.sin(theta);far=den>1e-6;w=f.copy();v=1-f.copy()
    w[far]=np.sin(f[far]*theta[far])/den[far];v[far]=np.sin((1-f[far])*theta[far])/den[far]
    return xyz,Rotation.from_quat(qa*v[:,None]+qb*w[:,None])

def rays(scan,poses,ext):
    r=np.array(scan['r'],dtype=float);a=scan['a']+np.arange(len(r))*scan['da']
    t=scan['time']+np.arange(len(r))*scan['tstep']
    p=pose(t,poses)
    if p is None:return None
    xyz,rot=p
    local=np.stack((np.cos(a),np.sin(a),np.zeros(len(a))),axis=-1)
    origin=xyz+rot.apply(np.broadcast_to(ext[:3],xyz.shape))
    dirs=rot.apply(Rotation.from_quat(ext[3:]).apply(local))
    return dict(o=origin,d=dirs,r=r,a=a,sha=scan['payload_sha256'],time=scan['time'])

def load(cache,seq,reg,z):
    p=cache/'chunks'/seq
    def chunk(pos):return json.loads(gzip.decompress((p/(str(pos)+'.json.gz')).read_bytes()))
    cal=chunk(reg['static']);ext=next(x[2] for x in cal['transforms'] if x[:2]==['base_link','laser'])
    data=np.loadtxt(z.open('per-sequence/'+seq+'/groundtruth.txt'))
    input_count=len(data)
    keep=np.r_[True,np.diff(data[:,0])!=0]
    ambiguous=np.unique(data[1:,0][(~keep[1:]) & np.any(data[1:]!=data[:-1],axis=1)])
    duplicate_count=int(np.sum(~keep));data=data[keep & ~np.isin(data[:,0],ambiguous)];assert np.all(np.diff(data[:,0])>0)
    stations={};all_sha=set();gt_error=[];compressed=set();first=None
    for i,(t,ids) in enumerate(zip(reg['grid'],reg['stations'])):
        shots=[];broken=False
        for target,pos in zip(t+np.array([-.09,0,.09]),ids):
            c=chunk(pos);compressed.add(c['compressed_sha256'])
            s=min(c['laser'],key=lambda v:abs(v['time']-target))
            if abs(s['time']-target)>.06:broken=True;break
            assert s['frame']=='laser'
            shot=rays(s,data,ext)
            if shot is None:broken=True;break
            shots.append(shot)
            if c['gt']:
                # Only exact archive timestamps; some sites lack GT at camera acquisition rates.
                frame=c['gt'][0];assert frame[:2]==['gt_map','base_link']
                j=np.argmin(abs(data[:,0]-frame[3]))
                if abs(data[j,0]-frame[3])<1e-6:gt_error.append(float(np.max(np.abs(data[j,1:]-frame[2]))))
        if broken:continue
        digest={x['sha'] for x in shots}
        if len(digest)!=3:continue
        assert not digest&all_sha;all_sha.update(digest)
        mid=shots[1];j=np.argmin(abs(mid['a']))
        stations[i]=dict(o=mid['o'][j],forward=mid['d'][j],t=mid['time'],shots=shots)
    return stations,dict(station_grid=len(reg['grid']),stations=len(stations),independent_scan_ids=len(all_sha),compressed_chunks=len(compressed),pose_native_exact_checks=len(gt_error),max_abs_native_pose_discrepancy=max(gt_error,default=None),native_messages=reg['native_scan_messages'],pose_count=reg['registered_poses'],duplicate_time_rows=duplicate_count,ambiguous_pose_stamps_removed=len(ambiguous),start_pose_stamp=data[0,0],end_pose_stamp=data[-1,0],laser_extrinsic=ext,pose_file_sha256=reg['registration_file_sha256'])

def queries(archive):
    out=[];seen=set()
    for i,s in archive.items():
        if i%4:continue
        shot=s['shots'][1]
        for deg in [-70,-35,0,35,70]:
            j=np.argmin(abs(shot['a']-np.deg2rad(deg)));r=shot['r'][j]
            if not .8<=r<=5.:continue
            for name,f in [('echo',1.),('through',.65)]:
                q=shot['o'][j]+shot['d'][j]*r*f
                k=(name,*np.floor(q/.20).astype(int))
                if k in seen:continue
                seen.add(k);out.append(dict(x=q,seed=i,bearing=deg,stratum=name))
    return out

def receipts(stations,qs):
    xyz=np.array([q['x'] for q in qs])
    answer={i: [] for i in stations}
    for i,s in stations.items():
        decisions=[]
        for shot in s['shots']:
            o=shot['o'];d=shot['d'];r=shot['r'];x=xyz[:,0,None]-o[:,0];y=xyz[:,1,None]-o[:,1];z=xyz[:,2,None]-o[:,2]
            along=x*d[:,0]+y*d[:,1]+z*d[:,2]
            perp=np.maximum(0.,x*x+y*y+z*z-along*along);ed=perp+(r-along)**2
            pp=[]
            for end,tube in MARGINS:
                occ=np.count_nonzero(ed<=end**2,axis=1)>=3
                free=np.count_nonzero((perp<=tube**2)&(along>0)&(r-along>=.30),axis=1)>=3
                pp.append(occ.astype(int)-free.astype(int))
            decisions.append(pp)
        v=np.array(decisions)
        o=(v==1).sum(axis=0);f=(v==-1).sum(axis=0)
        ans=((o>=2)&(f==0)).astype(int)-((f>=2)&(o==0)).astype(int)
        answer[i]=(ans,np.maximum(o,f))
    return answer

def range_view(s,q):
    diff=q-s['o'];r=np.linalg.norm(diff[:2])
    forward=s['forward'][:2];cos=np.dot(forward,diff[:2])/(np.linalg.norm(forward)*max(r,1e-12))
    return r if .55<=r<=5.5 and cos>=np.cos(np.deg2rad(85)) else None

def menu(q,old,new):
    olds={i:range_view(s,q) for i,s in old.items() if i%2==0}
    eligible=[]
    for j,s in new.items():
        if j%2:continue
        r=range_view(s,q)
        if r is None:continue
        matches=[(np.linalg.norm((old[i]['o']-s['o'])[:2]),abs(d-r),i) for i,d in olds.items() if d is not None]
        if not matches:continue
        mismatch,_,a=min(matches)
        if mismatch<=.7:eligible.append((j,a,float(mismatch),float(r)))
    best=None
    for v,w in itertools.combinations(eligible,2):
        s=new[v[0]];t=new[w[0]];gap=t['t']-s['t'];dist=np.linalg.norm((s['o']-t['o'])[:2])
        if not (1<=gap<=25 and dist>=.5):continue
        x=(q-s['o'])[:2];y=(q-t['o'])[:2];cos=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
        key=(v[2]+w[2],cos,v[0],w[0])
        if best is None or key<best[0]:best=(key,v,w,float(dist),float(gap))
    return best

def reference(stations,values,j,m,lo=-np.inf,hi=np.inf):
    votes=[(i,int(values[i][0][m,j])) for i,s in stations.items() if i%2 and lo<=s['t']<=hi and values[i][0][m,j]]
    signs=set(a for _,a in votes)
    if len(signs)!=1:return 0
    for (i,a),(k,_) in itertools.combinations(votes,2):
        if np.linalg.norm((stations[i]['o']-stations[k]['o'])[:2])>=.25:return a
    return 0

def collect(cache):
    registry=json.loads((cache/'sampling.json').read_text());z=zipfile.ZipFile(cache/'truth.zip')
    all_rows=[];meta={}
    for site in ['office1','corridor1','home1','cafe1']:
        old_name=site+'-1';old,meta[old_name]=load(cache,old_name,registry[old_name],z)
        qs=queries(old);ov=receipts(old,qs)
        for name in [x for x in sorted(registry) if x.startswith(site+'-') and x!=old_name]:
            new,meta[name]=load(cache,name,registry[name],z);nv=receipts(new,qs)
            stats=meta[name];stats['queries']=len(qs);stats['legal']=0
            for j,q in enumerate(qs):
                row=dict(visit=name,query=j,seed=q['seed'],bearing=q['bearing'],stratum=q['stratum'],current=[],menu=None,old=[reference(old,ov,j,m) for m in range(3)])
                pair=menu(q['x'],old,new)
                if pair:
                    _,e,l,d,g=pair;stats['legal']+=1
                    row['menu']=[dict(station=v[0],archive=v[1],mismatch=v[2],range=v[3],prior=ov[v[1]][0][:,j].tolist(),agreement=ov[v[1]][1][:,j].tolist(),paid=nv[v[0]][0][:,j].tolist()) for v in (e,l)]
                    row['separation_m']=d;row['separation_s']=g
                    row['current']=[reference(new,nv,j,m,new[e[0]]['t']-8,new[l[0]]['t']+8) for m in range(3)]
                all_rows.append(row)
            print(name,'queries',len(qs),'legal',stats['legal'],flush=True)
    write(ROOT/'measurements.json',all_rows);write(ROOT/'source_audit.json',meta)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);collect(p.parse_args().cache)
