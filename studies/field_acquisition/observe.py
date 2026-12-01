"""Register measured Ouster rays to fixed place probes; export only derived counts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
from scipy.spatial import cKDTree
from registry import P,V,h5py
from ouster.sdk import client
RADII=(.35,.25,.45)
LIMITS=(float('inf'),8.)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get_geometry(meta,shape):
    info=client.SensorInfo(meta);lut=client.XYZLut(info)
    f=np.ones(shape,np.uint32)
    one=lut(1000*f).reshape(-1,3);two=lut(2000*f).reshape(-1,3)
    slope=two-one;direction=slope/np.linalg.norm(slope,axis=1)[:,None]
    # Legacy Ouster ranges are measured from the lidar origin. The SDK LUT's
    # intercept lives on the beam line. Advancing by the released radial
    # baseline recovers the calibrated, rotating beam-emitter origin.
    baseline=float(json.loads(meta)['lidar_origin_to_beam_origin_mm'])*1.e-3
    origin=2*one-two+baseline*direction
    return lut,direction,origin,cKDTree(direction)

def measure(target,end,valid,distance,geometry):
    _,u,o,tree=geometry
    norm=np.linalg.norm(target)
    maxoffset=np.linalg.norm(o,axis=1).max()
    if norm<=max(RADII)+maxoffset:idx=np.flatnonzero(valid)
    else:
        half=np.arcsin(min(1.,(max(RADII)+maxoffset)/norm))
        nearby=np.asarray(tree.query_ball_point(target/norm,2*np.sin(half/2)+1e-8),int)
        idx=nearby[valid[nearby]]
    vec=target-o[idx];t=np.einsum('ij,ij->i',vec,u[idx])
    perpsq=np.maximum(0.,np.einsum('ij,ij->i',vec,vec)-t*t)
    hitsep=np.linalg.norm(end[idx]-target,axis=1)
    out={}
    for rad in RADII:
        forward_edge=np.sqrt(np.maximum(0.,rad**2-perpsq))
        hit=(hitsep<=rad)
        inner=.185 if rad==.35 else .53*rad
        pass_through=(perpsq<=inner**2)&(t>forward_edge)&(distance[idx]>=t+forward_edge+.25)
        for limit in LIMITS:
            usable=distance[idx]<=limit
            nhit=int(np.count_nonzero(hit&usable));npass=int(np.count_nonzero(pass_through&usable))
            value=1 if nhit>=3 else 0 if nhit==0 and npass>=3 else -1
            out[rad,limit]=(value,nhit,npass)
    return out

def one(item):
    name,q=item;raw=V/'raw_receipts'/name;native=P/'native'/name
    with h5py.File(V/q['pose']) as h:pose=np.linalg.inv(h['Ln_T_L0'][:]);sensor=h['Ln_T_L0'][:]
    ts=np.load(raw/'timestamps.npz');times=ts['ts_start'].astype(float)*1.e-6;ends=ts['ts_end'].astype(float)*1.e-6
    plan=[];traj=[]
    for a in q['anchors']:
        i=a['early'];T=pose[i]
        place=[]
        for length in (2,4,6):
            for z in (-.55,0.,.55):
                for j,axis in enumerate(((1,0),(0,1),(-1,0),(0,-1))):
                    loc=T@np.array([axis[0]*length,axis[1]*length,z,1.])
                    place.append((length,z,j,loc))
        for step,idx in zip(('reference1','reference2','early','away','return'),a['pre']+[i,a['away'],a['back']]):
            if idx is None:continue
            plan.append((a['a'],step,idx,place))
            xs=pose[min(i,idx):max(i,idx)+1,:3,3]
            traj.append(dict(seq=name,anchor=a['a'],stage=step,frame=idx,time=float(times[idx]),
                dt_from_early=times[idx]-times[i],sweep_s=float(ends[idx]-times[idx]),base_distance=float(np.linalg.norm(pose[idx,:3,3]-T[:3,3])),
                recorded_path_m=float(np.linalg.norm(np.diff(xs,axis=0),axis=1).sum())))
    input_rows=[];rows=[]
    geo=None
    for idx in sorted(set(z[2] for z in plan)):
        file=native/f'{idx:05d}.npz'
        with np.load(file) as f:
            ranges=f['ranges']
            input_rows.append(dict(seq=name,frame=idx,source_chunk_offset=int(f['chunk_offset']),source_chunk_size=int(f['chunk_size']),
                raw_sha256=str(f['raw_sha256']),packets_sha256=str(f['packet_sha256']),ranges_sha256=hashlib.sha256(ranges.tobytes()).hexdigest(),
                valid_returns=int((ranges>0).sum())))
        if geo is None:geo=get_geometry((raw/'ouster_metadata.json').read_text(),ranges.shape)
        points=geo[0](ranges).reshape(-1,3)
        validity=ranges.ravel()>0;dist=np.linalg.norm(points-geo[2],axis=1)
        for anchor,stage,index,targets in plan:
            if index!=idx:continue
            for l,z,j,loc in targets:
                target=(sensor[idx]@loc)[:3]
                for (rad,limit),(val,hits,through) in measure(target,points,validity,dist,geo).items():
                    rows.append([name,anchor,stage,idx,l,z,j,rad,limit,val,hits,through])
    return rows,traj,input_rows

def main():
    reg=json.loads((P/'registry.json').read_text());all_obs=[];all_traj=[];all_inputs=[]
    with ProcessPoolExecutor(6) as pool:
        for a,b,c in pool.map(one,reg.items()):all_obs.extend(a);all_traj.extend(b);all_inputs.extend(c)
    with (P/'receipts.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seq','anchor','stage','frame','range','height','direction','radius','max_range','value','hit','through']);w.writerows(all_obs)
    for name,items in (('traj.json',all_traj),('source_hashes.json',all_inputs)):
        (P/name).write_text(json.dumps(items,separators=(',',':'),allow_nan=False)+'\n')
    print('probe-stage records',len(all_obs),'acquisitions',len(all_inputs))
if __name__=='__main__':main()
