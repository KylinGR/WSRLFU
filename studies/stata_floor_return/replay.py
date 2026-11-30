"""Causal reporting on actual pre-excursion and returning mobile-robot scans."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from acquire import P,CACHE

def first_receipt(times,states):
    start=None;last=2
    for tick,raw in zip(times,states):
        s=int(raw);t=int(tick)
        if s==2:
            start=None;last=2;continue
        if start is None or last!=s or t-start>1500000:
            start=t;last=s;continue
        if t-start>=500000:
            return dict(value=s,start_us=start,end_us=t)
    return None

def reports(receipts, start_us):
    hits=[r for r in receipts if r]
    raw=max(r['end_us'] for r in hits) if len(hits)==4 else None
    witnesses=[r['end_us'] for r in hits if r['value']==1]
    coarse=min(witnesses) if witnesses else raw
    elapsed=lambda x:None if x is None else (x-start_us)*1e-6
    return {'status_seconds':elapsed(coarse),'raw_seconds':elapsed(raw)}

def run_sequence(log,parts,tmp,binary,radius):
    files=[CACHE/f'{log}_part{k}.poses' for k in parts]
    positions=[np.loadtxt(f,delimiter=',',ndmin=2) for f in files]
    first=positions[0]
    anchors=[int(np.abs(first[:,0]-(first[0,0]+q*(first[-1,0]-first[0,0]))).argmin()) for q in (.1,.3,.5,.7,.9)]
    centers=[];jobs=[]
    for a in anchors:
        ts,x,y,yaw=first[a]
        for rad in (2,4):
            for theta in yaw+np.arange(4)*np.pi/2:
                centers.append((x+rad*np.cos(theta),y+rad*np.sin(theta)))
            jobs.append(dict(anchor_us=int(ts),range_m=rad))
    sites=tmp/f'{log}.sites';np.savetxt(sites,centers,fmt='%.16g')
    scans=[]
    for k,source,pose in zip(parts,files,positions):
        dest=tmp/f'{log}-{k}-{radius}.states'
        subprocess.run([binary,source,CACHE/f'{log}_part{k}.scans',sites,dest,str(radius)],check=True)
        with dest.open() as fh:
            rows=list(csv.reader(fh))
        times=np.array([int(t) for t,s in rows],dtype=np.int64)
        states=np.frombuffer(''.join(s for t,s in rows).encode('ascii'),dtype=np.uint8).reshape(-1,len(centers))-ord('0')
        assert np.array_equal(times,pose[:,0].astype(np.int64)) and np.all(states<=2) and np.all(np.diff(times)>0)
        scans.append((times,states))
    before,after=scans
    for i,job in enumerate(jobs):
        sel=abs(before[0]-job['anchor_us'])<=2_000_000
        old=[first_receipt(before[0][sel],before[1][sel,4*i+j]) for j in range(4)]
        new=[first_receipt(after[0],after[1][:,4*i+j]) for j in range(4)]
        job.update(centers=centers[4*i:4*i+4],outbound=old,returning=new,**reports(new,int(after[0][0])))
    return dict(log=log,parts=parts,rows=[len(s[0]) for s in scans],bounds_us=[[int(s[0][0]),int(s[0][-1])] for s in scans],seconds_between_registered_segments=float((after[0][0]-before[0][-1])*1e-6),return_span_s=float((after[0][-1]-after[0][0])*1e-6),jobs=jobs)

def summarize(trips):
    jobs=[(r,j) for r in trips for j in r['jobs']]
    fields=[(a,b) for r,j in jobs for a,b in zip(j['outbound'],j['returning'])]
    pairs=[(a,b) for a,b in fields if a and b]
    raw=[j['raw_seconds'] for _,j in jobs if j['raw_seconds'] is not None]
    together=[j['raw_seconds']-j['status_seconds'] for _,j in jobs if j['raw_seconds'] is not None]
    times={}
    for t in (0,10,30,60):
        valid=[j for r,j in jobs if r['return_span_s']>=t]
        times[t]={'at_risk':len(valid),'status':sum(j['status_seconds'] is not None and j['status_seconds']<=t for j in valid),'raw':sum(j['raw_seconds'] is not None and j['raw_seconds']<=t for j in valid)}
    return dict(sessions=len(trips),jobs=len(jobs),fields=len(fields),initially_read=sum(a is not None for a,b in fields),fresh_on_return=sum(b is not None for a,b in fields),fresh_both_legs=len(pairs),same_value=sum(a['value']==b['value'] for a,b in pairs),different_value=sum(a['value']!=b['value'] for a,b in pairs),status_only=sum(j['raw_seconds'] is None and j['status_seconds'] is not None for _,j in jobs),both=len(raw),neither=sum(j['status_seconds'] is None for _,j in jobs),status_sooner_in_both=sum(v>0 for v in together),status_headstart_median_s=float(np.median(together)) if together else None,completion_by_return_second=times)

def main():
    args=argparse.ArgumentParser();args.add_argument('--primary-only',action='store_true');params=args.parse_args()
    registry=json.loads((P/'registry.json').read_text())
    for row in json.loads((P/'sources.json').read_text()):
        digest=hashlib.sha256()
        with (CACHE/row['file']).open('rb') as fh:
            for block in iter(lambda:fh.read(1<<20),b''): digest.update(block)
        assert digest.hexdigest()==row['sha256']
    catalog={}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir);binary=tmp/'rays'
        subprocess.run(['c++','-std=c++17','-O3',P/'ray_states.cpp','-o',binary],check=True)
        for radius in ([.2] if params.primary_only else [.2,.15,.25]):
            trips=[run_sequence(r['log'],r['parts'],tmp,binary,radius) for r in registry if r['eligible']]
            name=f'{radius:.2f}';(P/('receipts_'+name+'.json')).write_text(json.dumps(trips,indent=2)+'\n')
            catalog[name]=dict(total=summarize(trips),by_route={r['log']:summarize([r]) for r in trips})
            print(radius,catalog[name]['total'],flush=True)
    (P/'results.json').write_text(json.dumps(catalog,indent=2)+'\n')
if __name__=='__main__':main()
