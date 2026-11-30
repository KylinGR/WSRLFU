"""Fetch preregistered native scans and per-recording calibration without fetching whole RGB bags."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse,gzip,hashlib,json,os,time,zipfile
import numpy as np
import source

def read(p):
    return json.loads(p.read_text())

def run(cache,workers):
    ids=list(sorted((cache/'indices').glob('*.json')))
    assert len(ids)==19
    z=zipfile.ZipFile(cache/'truth.zip')
    jobs=[];registries={}
    for f in ids:
        m=read(f);seq=m['seq'];poses=np.loadtxt(z.open('per-sequence/'+seq+'/groundtruth.txt'))
        cs=[x for x in m['chunks'] if x['laser']]; centers=np.array([(x['a']+x['b'])/2 for x in cs])
        start=max(centers.min(),poses[0,0])+.4;end=min(centers.max(),poses[-1,0])-.4
        n=min(56,1+int((end-start)/.65));grid=np.linspace(start,end,n)
        indices=np.argmin(np.abs(centers[None,:,None]-(grid[:,None,None]+np.array([-.09,0,.09]))),axis=1)
        stations=[[cs[j]['pos'] for j in row] for row in indices]
        static=next(c for c in m['chunks'] if c['static'])
        needed={c for r in stations for c in r}|{static['pos']}
        registries[seq]=dict(grid=grid.tolist(),stations=stations,static=static['pos'],footer_sha256=m['footer_sha256'],native_scan_messages=sum(c['laser'] for c in cs),registered_poses=len(poses),registration_file_sha256=hashlib.sha256(z.read('per-sequence/'+seq+'/groundtruth.txt')).hexdigest())
        jobs.extend((m,c) for c in m['chunks'] if c['pos'] in needed)
    source.write(cache/'sampling.json',registries)
    def fetch(job):
        m,c=job;f=cache/'chunks'/m['seq']/(str(c['pos'])+'.json.gz')
        if f.exists():return
        f.parent.mkdir(exist_ok=True,parents=True)
        d=source.read_chunk(m,c);tmp=f.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(d,separators=(',',':')).encode(),compresslevel=2));tmp.replace(f)
    # Interleave captures; data workers parse sensor records only, with no decisions.
    with ThreadPoolExecutor(max_workers=workers) as e:
        futures=[e.submit(fetch,job) for job in jobs];fail=[]
        for i,k in enumerate(as_completed(futures),1):
            try:k.result()
            except Exception as exc:fail.append(str(exc))
            if i%100==0:print(i,'/',len(jobs),'failed',len(fail),flush=True)
    if fail:raise RuntimeError(fail[:10])
    print('complete',len(jobs),sum(len(v['grid']) for v in registries.values()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('--workers',type=int,default=56);a=p.parse_args();run(a.cache,a.workers)
