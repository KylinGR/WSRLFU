"""Read only the registered native scans, camera images and calibration from the official archive."""
import json,sys,urllib.request,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from registry import P,V,url,h5py,sha
range_directory = V if (V/'range_file.py').is_file() else V.parent/'field_acquisition'
sys.path.insert(0, str(range_directory))
from range_file import RangeFile
from ouster.sdk import client
name='spot_indoor_stairs';out=P/'source';out.mkdir(exist_ok=True)
s=url(name,'data.h5');response=urllib.request.urlopen(urllib.request.Request(s,method='HEAD'),timeout=30)
size=int(response.headers['Content-Length']);tag=response.headers['ETag']
file=RangeFile(s,size,out/'h5_ranges',block=262144,budget=300_000_000)
reg=json.loads((P/'registry.json').read_text())[name];fs=sorted(int(x) for x in reg['snapshots'])
with h5py.File(out/(name+'_pose_gt.h5')) as q:target=q['ts'][:].astype(np.int64)
rows=[]
with h5py.File(file) as q:
    print('root',list(q),'ovc',list(q['ovc']),'ouster',list(q['ouster']),flush=True)
    sensor=q['ouster/ts_start'][:].astype(np.int64);end=q['ouster/ts_end'][:].astype(np.int64);rgb=q['ovc/ts'][:].astype(np.int64)
    # Poses made by the publisher are indexed at a LiDAR time; compare both processed timestamp conventions.
    print('pose',len(target),target[:4], 'scan',len(sensor),sensor[:4],end[:4],'RGB',rgb[:3],flush=True)
    print([(k,q[k].shape,q[k].dtype,q[k].chunks) for k in ('ouster/data','ovc/rgb/data')],flush=True)
    timings=dict(pose=target,laser=sensor,laser_end=end,camera=rgb);np.savez_compressed(out/'timestamps.npz',**timings)
    meta=q['ouster/metadata'][()];meta=meta if isinstance(meta,bytes) else str(meta).encode()
    (out/'metadata.json').write_bytes(meta);M=client.SensorInfo(meta.decode());lut=client.XYZLut(M)
    for j in fs:
        # Match the end of the actual sweep, as M3ED fasterLIO trajectory utility pairs poses to ouster/ts_end.
        ix=int(np.argmin(abs(end-target[j])));ci=int(np.argmin(abs(rgb-target[j])))
        assert abs(end[ix]-target[j])<2000
        raw=q['ouster/data'][ix];pack=client.Packets([client.LidarPacket(z,M) for z in raw],M)
        scan=next(iter(client.Scans(pack)));rg=scan.field(client.ChanField.RANGE)
        np.savez_compressed(out/f'end_native_{j:04d}.npz',ranges=rg)
        im=q['ovc/rgb/data'][ci];f=out/f'camera_{j:04d}.png';Image.fromarray(im).save(f)
        rows.append(dict(pose=j,pose_us=int(target[j]),lidar=ix,lidar_s=int(sensor[ix]),lidar_e=int(end[ix]),
            rgb=ci,rgb_us=int(rgb[ci]),rgb_image_shape=list(im.shape),lidar_packet_sha256=sha(raw.tobytes()),
            lidar_ranges_sha256=sha(rg.tobytes()),camera_array_sha256=sha(im.tobytes()),valid=int((rg>0).sum())))
        print('done',j,ix,ci,rows[-1]['valid'],flush=True)
    result=dict(source_url=s,etag=tag,total_bytes=size,downloaded_bytes=file.downloaded,rows=rows)
    (P/'end_raw_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
