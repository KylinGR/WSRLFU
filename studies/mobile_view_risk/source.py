"""Read selected members of public, per-video Apple archives using verified byte ranges."""
from hashlib import sha256
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

HERE=Path(__file__).resolve().parent
BASE='https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod'
REGISTRY=HERE/'registry.json'
CACHE=Path(os.environ.get('MOBILE_RISK_FRAMES','/tmp/semantic-arkit-frames'))
ARCHIVES=Path(os.environ.get('MOBILE_RISK_ARCHIVES','/tmp/semantic-arkit-data'))
FIELDS=('lowres_wide','lowres_depth','lowres_wide_intrinsics')

def get_range(url,spec):
    last=None
    for attempt in range(4):
        try:
            req=Request(url,headers={'Range':'bytes='+spec,'User-Agent':'Scientific-reproduction/1.0','Accept-Encoding':'identity'})
            with urlopen(req,timeout=40) as response:
                if response.status!=206:
                    raise RuntimeError('A byte-range response is required')
                where,total=response.headers['Content-Range'].split('/') 
                first,lastpos=map(int,where.split()[1].split('-'))
                total=int(total)
                if spec.startswith('-'):
                    assert first==max(0,total-int(spec[1:])) and lastpos+1==total
                else:
                    aa,bb=map(int,spec.split('-'));assert (aa,bb)==(first,lastpos)
                block=response.read()
                assert len(block)==lastpos-first+1
                return first,total,block
        except Exception as exc:
            last=exc
            time.sleep(.35*(attempt+1))
    raise RuntimeError(f'Failed public byte range {spec}: {last}')

class RangeZip(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0
        start,self.size,tail=get_range(url,'-65557')
        self.buffers=[(start,tail)]
    def seekable(self):return True
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else (self.pos if whence==1 else self.size)+offset
        return self.pos
    def tell(self):return self.pos
    def prime(self,start,size):
        size=min(self.size-start,size)
        for off,block in self.buffers:
            if off<=start and start+size<=off+len(block):return
        first,total,block=get_range(self.url,f'{start}-{start+size-1}')
        assert total==self.size and first==start
        self.buffers.append((start,block))
    def read(self,n=-1):
        if self.pos<0:raise ValueError(self.pos)
        n=self.size-self.pos if n<0 else min(self.size-self.pos,n)
        if n<=0:return b''
        start=self.pos;self.prime(start,n);self.pos+=n
        for off,block in reversed(self.buffers):
            if off<=start and start+n<=off+len(block):
                return block[start-off:start-off+n]
        raise RuntimeError('range lookup failed')

def timestamp(name):
    return float(Path(name).stem.split('_')[-1])

def fetch(video):
    vid=video['video_id']
    out=CACHE/vid;out.mkdir(parents=True,exist_ok=True)
    if (out/'source.json').exists():return vid
    local=ARCHIVES/(vid+'.zip')
    url=f"{BASE}/{video['fold']}/{vid}.zip"
    remote=None if local.exists() and zipfile.is_zipfile(local) else RangeZip(url)
    digests={}
    with zipfile.ZipFile(local if remote is None else remote) as z:
        files={x.filename:x for x in z.infolist() if not x.is_dir()}
        def save(name,localname):
            item=files[name]
            if remote:remote.prime(item.header_offset,30+len(name.encode())+65535+item.compress_size)
            data=z.read(item)
            assert zlib.crc32(data)&0xffffffff==item.CRC
            (out/localname).write_bytes(data)
            digests[localname]=dict(member=name,bytes=len(data),sha256=sha256(data).hexdigest())
            return data
        ann=next(n for n in files if n.endswith('_3dod_annotation.json'))
        traj=next(n for n in files if n.endswith('/lowres_wide.traj'))
        # Exposure selection uses depth, RGB and pose timestamps, never labels.
        source_poses=save(traj,'poses.txt')
        pose_times=sorted(float(x.split()[0]) for x in source_poses.splitlines() if x.strip())
        by={}
        for f in FIELDS:
            by[f]={timestamp(n):n for n in files if '/'+f+'/' in n}
        import bisect
        def closest(t,array):
            k=bisect.bisect_left(array,t)
            return min(array[max(0,k-1):k+1],key=lambda s:(abs(s-t),s))
        ints=sorted(by[FIELDS[2]])
        ts=sorted(t for t in by[FIELDS[0]].keys() & by[FIELDS[1]].keys() if ints and pose_times and
            abs(t-closest(t,ints))<=.00101 and abs(t-closest(t,pose_times))<.005)
        if len(ts)<3:raise ValueError(('incomplete authored source',vid,len(ts)))
        times=[closest(ts[0]+q*(ts[-1]-ts[0]),ts) for q in (.2,.5,.8)]
        if len(set(times))<3:raise ValueError(('duplicate exposures',vid,times))
        for i,t in enumerate(times):
            save(by[FIELDS[0]][t],f'frame{i}.png')
            save(by[FIELDS[1]][t],f'depth{i}.png')
            save(by[FIELDS[2]][closest(t,ints)],f'intrinsics{i}.txt')
        save(ann,'annotation.json')
        tmp=out/'source.tmp';tmp.write_text(json.dumps(dict(visit=video,url=url,times=times,valid_paired_frames=len(ts),members=digests),indent=2)+'\n');tmp.replace(out/'source.json')
    return vid

def safety(split):
    if split!='development':
        from freeze import verify
        verify()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('development','calibration','test'));p.add_argument('--workers',type=int,default=8)
    args=p.parse_args();safety(args.split)
    group=json.loads(REGISTRY.read_bytes())[args.split]
    with ThreadPoolExecutor(args.workers) as pool:
        futures=[(v,pool.submit(fetch,v)) for v in group]
        errors=[]
        for v,f in futures:
            try:print('ready',f.result(),flush=True)
            except Exception as e:
                errors.append((v['video_id'],str(e)));print('unavailable',v['video_id'],str(e),flush=True)
    if errors:raise SystemExit(f'{len(errors)} public sources unavailable')
