"""Fetch the authors' Zenodo file through its public range interface and verify the original checksum."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import time
from urllib.request import urlopen,Request

NAME='Robot@Home-dataset_labelled-rgbd-data_plain-text_all.tgz'
URL='https://zenodo.org/api/records/3901564/files/'+NAME+'/content'
SIZE=5782381851
MD5='e562d4e494a5ac1c83ef0edd6a768f90'
BLOCK=8<<20


def fetch(root,workers):
    root.mkdir(parents=True,exist_ok=True)
    parts=root/'chunks';parts.mkdir(exist_ok=True)
    def part(i):
        lo=i*BLOCK;hi=min(SIZE,lo+BLOCK)-1
        name=parts/f"{i:05d}.bin";n=hi-lo+1
        if name.exists() and name.stat().st_size==n:return
        last=None
        for attempt in range(5):
            try:
                req=Request(URL+f'?block={i}',headers={'Range':f'bytes={lo}-{hi}','User-Agent':'RobotAtHome-public-reproduction'})
                with urlopen(req,timeout=100) as f:
                    if f.status!=206 or f.getheader('Content-Range')!=f'bytes {lo}-{hi}/{SIZE}':
                        raise ValueError(str((f.status,f.getheader("Content-Range"))))
                    b=f.read(n+1)
                if len(b)!=n:raise ValueError("incomplete byte range")
                tmp=name.with_suffix('.part');tmp.write_bytes(b);tmp.replace(name)
                return
            except Exception as exc:
                last=exc;time.sleep(1+3*attempt)
        raise RuntimeError((i,str(last)))
    allparts=range((SIZE+BLOCK-1)//BLOCK)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n,_ in enumerate(ex.map(part,allparts)):
            if n%50==0:print("verified chunks",n+1,flush=True)
    tmp=root/(NAME+'.part');md=hashlib.md5();sha=hashlib.sha256()
    with tmp.open('wb') as target:
        for i in allparts:
            b=(parts/f"{i:05d}.bin").read_bytes();md.update(b);sha.update(b);target.write(b)
    if md.hexdigest()!=MD5:raise RuntimeError("author MD5 mismatch")
    tmp.replace(root/NAME)
    print(json.dumps(dict(bytes=SIZE,md5=md.hexdigest(),sha256=sha.hexdigest())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--workers',type=int,default=12)
    a=p.parse_args();fetch(a.root,a.workers)
