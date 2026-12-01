"""Independently reconstruct dated centers and kitchen optical checks from publisher bytes."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
OFFSETS = np.array([(0,0,0),(.02,0,0),(-.02,0,0),(0,.02,0),(0,-.02,0),(0,0,.02),(0,0,-.02)])
MAP_TO_CAMERA = (
    'map','odom','base_footprint','base_link','torso_lift_link','head_pan_link',
    'head_tilt_link','head_l_stereo_camera_link','head_l_stereo_camera_frame',
    'head_rgbd_sensor_rgb_frame',
)


def verify_sources(archive, observed):
    anchors = defaultdict(list)
    counts = Counter()
    with ZipFile(archive) as z:
        for v in observed['visits'].values():
            for pid, state in v['planes'].items():
                raw = z.read(state['members'][0])
                marker = b'DATA binary\n'
                offset = raw.index(marker) + len(marker)
                n = state['npoints']
                width = sum(map(int,next(line for line in raw[:offset].splitlines() if line.startswith(b'SIZE ')).split()[1:]))
                end = offset + n*width
                assert len(raw)>=end and not any(raw[end:])
                points = np.ndarray((n,3),buffer=raw,offset=offset,dtype='<f4',strides=(width,4))
                valid = points[np.isfinite(points).all(axis=1)]
                # Both the science program and this reader agree on the shape of the old box.
                np.testing.assert_array_equal(state['box'],np.r_[np.nextafter(valid[:,:2].min(0).astype(float),-np.inf),
                                                               np.nextafter(valid[:,:2].max(0).astype(float),np.inf)])
                counts['surfaces']+=1
                counts['padded_surfaces']+=int(end<len(raw))
                found=[]
                if len(state['members'])==2:
                    for ln in z.read(state['members'][1]).decode().splitlines():
                        parts=ln.split()
                        if not parts:continue
                        name,*body=parts
                        truth=[s.lower() for s in body if s.lower() in ('true','false')]
                        assert len(truth)==1
                        counts['named_lines']+=1
                        counts['embedded_floor_markers']+=int(body[-1].lower() not in ('true','false'))
                        if truth[0]=='true':
                            counts['floor_lines']+=1
                            continue
                        indices=sorted({int(s) for s in body if s.lower() not in ('true','false')})
                        pts=points[indices].astype(float);pts=pts[np.isfinite(pts).all(axis=1)]
                        rec=state['receipts'][len(found)]
                        assert rec['name']==name and rec['n']==len(pts)
                        found.append(name)
                        if len(pts)>=32:
                            mid=np.quantile(pts,.5,axis=0)
                            np.testing.assert_array_equal(mid[:2],rec['xy'])
                            counts['qualifying_centers']+=1
                            if v['room']=='Kitchen' and v['visit']==2:
                                ds=((pts-mid)**2).sum(axis=1)
                                anchors[name].append((len(pts),int(pid),pts[np.argmin(ds)],mid[:2]))
                        else:
                            assert rec['xy'] is None
                assert len(found)==len(state['receipts'])
    return dict(counts),{name:sorted(contenders,key=lambda v:(-v[0],v[1]))[0][2]
                          for name,contenders in anchors.items() if max(np.linalg.norm(a[3]-b[3]) for a in contenders for b in contenders)<=.05}


def stamp(when):
    return when.sec + when.nanosec * 1e-9


def frame_transform(translation, quaternion):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_quat(quaternion).as_matrix()
    T[:3,3]=translation
    return T


def interpolate(t, times, entries):
    j=bisect_left(times,t)
    if 0<j<len(times) and max(t-times[j-1],times[j]-t)<=.1:
        alpha=(t-times[j-1])/(times[j]-times[j-1])
        left,right=entries[j-1],entries[j]
        rotation=Rotation.from_quat(left[1])
        delta=(rotation.inv()*Rotation.from_quat(right[1])).as_rotvec()
        q=(rotation*Rotation.from_rotvec(alpha*delta)).as_quat()
        return frame_transform((1-alpha)*left[0]+alpha*right[0],q)
    idx=min(range(max(0,j-1),min(len(times),j+1)),key=lambda k:abs(times[k]-t))
    if abs(times[idx]-t)<=.05:
        return frame_transform(*entries[idx])
    return None


def validate_bag(path, anchors, witness, declared):
    metadata=json.loads((HERE/'native_sources.json').read_text())[path.name]
    h=hashlib.sha256();crc=0
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):
            h.update(b);crc=zlib.crc32(b,crc)
    assert h.hexdigest()==metadata['sha256'] and f'{crc:08x}'==metadata['crc32'] and path.stat().st_size==metadata['size']
    store=get_typestore(Stores.ROS1_NOETIC)
    dynamic=defaultdict(dict); static={}; intrinsics={}
    result={k:[[] for _ in OFFSETS] for k in anchors}
    totals=Counter()
    with Reader(path) as reader:
        setup=[c for c in reader.connections if c.topic in ('/tf','/tf_static') or c.topic.endswith('/rgb/camera_info')]
        for c,t,data in reader.messages(connections=setup):
            if c.msgtype not in store.types:
                store.register(get_types_from_msg(c.msgdef.data,c.msgtype))
            msg=store.deserialize_ros1(data,c.msgtype)
            if c.topic.endswith('/camera_info'):
                intrinsics[stamp(msg.header.stamp)]=(msg.header.frame_id.strip('/'),msg.P)
                continue
            for tf in msg.transforms:
                edge=(tf.header.frame_id.strip('/'),tf.child_frame_id.strip('/'))
                tr=tf.transform.translation;rot=tf.transform.rotation
                val=(np.array([tr.x,tr.y,tr.z]),np.array([rot.x,rot.y,rot.z,rot.w]))
                if c.topic=='/tf_static':static[edge]=frame_transform(*val)
                else:dynamic[edge][stamp(tf.header.stamp)]=val
        paths={}
        for edge,seq in dynamic.items():
            times=sorted(seq);paths[edge]=(times,[seq[t] for t in times])
        intr_times=np.array(sorted(intrinsics));latest=-np.inf
        depth=[c for c in reader.connections if c.topic.endswith('/depth_registered/image_raw')]
        for c,t,data in reader.messages(connections=depth):
            msg=store.deserialize_ros1(data,c.msgtype)
            ts=stamp(msg.header.stamp);totals['all_depth_frames']+=1
            if ts-latest<.5:continue
            latest=ts;totals['sampled']+=1
            cam_t=intr_times[np.argmin(abs(intr_times-ts))]
            frame,P=intrinsics[cam_t]
            if abs(cam_t-ts)>.1 or frame!=msg.header.frame_id.strip('/'):continue
            matrices=[]
            for edge in zip(MAP_TO_CAMERA,MAP_TO_CAMERA[1:]):
                matrix=static.get(edge)
                if matrix is None:matrix=interpolate(ts,*paths[edge])
                if matrix is None:break
                matrices.append(matrix)
            if len(matrices)!=len(MAP_TO_CAMERA)-1:continue
            totals['posed_frames']+=1
            pose=np.linalg.multi_dot(matrices);cam_from_map=np.linalg.inv(pose)
            xyz0=pose[:3,3]
            assert msg.encoding=='16UC1' and not msg.is_bigendian
            depthmetres=(np.frombuffer(msg.data,dtype='<u2').reshape(msg.height,msg.step//2)[:,:msg.width]*.001)
            proj=np.array(P).reshape(3,4)
            for name,point in anchors.items():
                for z,shift in enumerate(OFFSETS):
                    cam=cam_from_map@np.r_[point+shift,1.]
                    if not .4<=cam[2]<=4.:continue
                    uvw=proj@cam
                    u,v=np.rint(uvw[:2]/uvw[2]).astype(int)
                    if not 0<u<msg.width-1 or not 0<v<msg.height-1:continue
                    patch=depthmetres[v-1:v+2,u-1:u+2]
                    if not np.logical_and(patch>=.4,patch<=4).all():continue
                    typ='near' if abs(patch[1,1]-cam[2])<=.025 else ('clear' if (patch>cam[2]+.06).all() else 'other')
                    result[name][z].append([ts,*xyz0,typ])
    for key,value in totals.items():assert declared['counts'][key]==value
    checks=0
    for name,groups in result.items():
        for recomputed,original in zip(groups,witness[name]):
            assert [x[4] for x in recomputed]==[x[4] for x in original]
            if recomputed:
                np.testing.assert_allclose([x[:4] for x in recomputed],[x[:4] for x in original],rtol=0,atol=3e-7)
            checks+=len(original)
    return {**totals,'valid_point_view_offset_checks':checks}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path);parser.add_argument('bags',type=Path)
    args=parser.parse_args()
    obs=json.loads((HERE/'observations.json').read_text())
    source, anchors=verify_sources(args.archive,obs)
    declared=json.loads((HERE/'native_rays.json').read_text())
    frames=json.loads(gzip.decompress((HERE/'native_ray_frames.json.gz').read_bytes()))
    assert len(anchors)==declared['anchors'] and sorted(anchors)==sorted(declared['jobs'])
    old=validate_bag(args.bags/'scene2.bag',anchors,frames['old'],declared['old'])
    cur=validate_bag(args.bags/'scene3.bag',anchors,frames['new'],declared['current'])
    out={'status':'passed','point_clouds':source,'old_depth':old,'current_depth':cur}
    (HERE/'source_verification.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out)
