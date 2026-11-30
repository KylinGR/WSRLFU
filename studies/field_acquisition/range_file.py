"""Auditable read-only byte ranges, with a bounded cache and offline replay."""
import io
import json
from pathlib import Path
from hashlib import sha256
import urllib.request


class RangeFile(io.RawIOBase):
    def __init__(self,url,size,directory,block=65536,budget=100_000_000,offline=False):
        super().__init__()
        self.url=url;self.size=size;self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.block=block;self.budget=budget;self.offline=offline;self.at=0
        self.downloaded=0;self.used={};self.cache={}
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.at
    def seek(self,offset,whence=0):
        self.at=offset if whence==0 else self.at+offset if whence==1 else self.size+offset
        if self.at<0:raise ValueError('Negative position')
        return self.at
    def chunk(self,offset):
        end=min(offset+self.block,self.size)-1
        path=self.directory/f'{offset:012d}-{end:012d}.bin'
        if offset not in self.cache:
            if path.exists():
                data=path.read_bytes()
            else:
                if self.offline:raise IOError(f'Missing frozen range {offset}:{end}')
                if self.downloaded+end-offset+1>self.budget:raise IOError('Read budget exceeded')
                req=urllib.request.Request(self.url,headers={'Range':f'bytes={offset}-{end}'})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(req,timeout=40) as response:
                            if response.status!=206:raise IOError('Server did not honor byte range')
                            expected=f'bytes {offset}-{end}/{self.size}'
                            if response.headers.get('Content-Range')!=expected:
                                raise IOError(f'Incorrect range response: {response.headers.get("Content-Range")}')
                            data=response.read(end-offset+2)
                        if len(data)!=end-offset+1:raise IOError(f'Truncated range {offset}:{end}: {len(data)} bytes')
                        break
                    except Exception:
                        if attempt==2:raise
                path.write_bytes(data);self.downloaded+=len(data)
            assert len(data)==end-offset+1
            self.used[str(path)]=dict(offset=offset,end=end,bytes=len(data),sha256=sha256(data).hexdigest())
            if len(self.cache)>=128:self.cache.pop(next(iter(self.cache)))
            self.cache[offset]=data
        return self.cache[offset]
    def read(self,size=-1):
        if size<0:size=self.size-self.at
        if size>8_000_000:raise IOError('Single read exceeded deliberate 8 MB limit')
        stop=min(self.at+size,self.size);pieces=[]
        while self.at<stop:
            base=self.at//self.block*self.block;data=self.chunk(base)
            begin=self.at-base;amount=min(stop-self.at,len(data)-begin)
            pieces.append(data[begin:begin+amount]);self.at+=amount
        return b''.join(pieces)
    def readinto(self,b):
        data=self.read(len(b));b[:len(data)]=data
        return len(data)
    def manifest(self):
        return dict(url=self.url,total_file_bytes=self.size,downloaded_bytes=self.downloaded,
                    block_size=self.block,ranges=self.used)
