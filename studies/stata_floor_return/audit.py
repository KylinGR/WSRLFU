"""Independent native-ray and first-receipt audit for every disk, including missing reports."""
import argparse,csv,hashlib,itertools,json,math,os
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import numpy as np
P=Path(__file__).resolve().parent
RADII=(.15,.2,.25)
def hsum(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def native_pose(p):
    with p.open() as f:rows=list(csv.reader(f))
    ticks=np.asarray([int(a[0]) for a in rows],dtype=np.int64)
    assert len(ticks)>0 and (np.diff(ticks)>0).all() and all(len(r)==4 for r in rows)
    return ticks,np.asarray([a[1:] for a in rows],dtype=float)
def centers_from_pose(times,pose):
    out=[];xy=[]
    for rank in (1,3,5,7,9):
        target=(10-rank)*int(times[0])+rank*int(times[-1]);j=min(range(len(times)),key=lambda i:abs(int(times[i])*10-target))
        pos=pose[j];forward=np.array([math.cos(pos[2]), math.sin(pos[2])]);left=np.array([-forward[1],forward[0]])
        for d in (2,4):
            out.append((int(times[j]),d))
            xy.extend(pos[:2]+d*u for u in (forward,left,-forward,-left))
    return out,np.array(xy)
def classify(scans,times,pose,centers,anchors,phase):
    states=np.full((len(RADII),len(times),len(centers)),2,dtype=np.uint8)
    nonzero=0;beams=0;usable=0;gaps=[];actual_rows=0
    with scans.open('rb') as f:
        for i,line in enumerate(f):
            arr=np.fromstring(line,sep=',')
            assert i<len(times) and int(line.split(b',',1)[0])==times[i] and arr[2]>0
            raw=arr[4:];n=len(raw);assert n==int(arr[3]) and n==arr[3]
            actual_rows+=1
            if n==0:continue
            nonzero+=1;beams+=n
            valid=(raw>=.05)&(raw<=30)&np.isfinite(raw);usable+=int(valid.sum())
            if not valid.any():continue
            offset=centers-pose[i,:2]
            ids=np.flatnonzero(np.linalg.norm(offset,axis=1)<=30.25)
            if phase==0:ids=ids[np.abs(times[i]-anchors[ids//4])<=2_000_000]
            if not len(ids):continue
            # Full native world-frame beam vectors; no angular-index neighborhood or polar clipping.
            angles=pose[i,2]+arr[1]+np.flatnonzero(valid)*arr[2]
            ux=np.cos(angles);uy=np.sin(angles);ran=raw[valid]
            dx=offset[ids,0,None];dy=offset[ids,1,None]
            px=ran*ux;py=ran*uy
            endpoint_d2=(px-dx)**2+(py-dy)**2
            # Signed parallel and perpendicular components of the disk-center offset.
            along=dx*ux+dy*uy;cross2=(dx*uy-dy*ux)**2
            for k,rad in enumerate(RADII):
                R2=rad*rad;hits=np.count_nonzero(endpoint_d2<=R2,axis=1)
                chord=np.sqrt(np.maximum(0,R2-cross2))
                rear=along+chord
                through=(cross2<=R2)&(rear>=0)&(ran>=rear+.25)
                clear=np.count_nonzero(through,axis=1)
                states[k,i,ids]=np.where(hits>=3,1,np.where((hits==0)&(clear>=3),0,2))
    assert actual_rows==len(times)
    return states,dict(rows=actual_rows,nonempty_rows=nonzero,beams=beams,valid_beams=usable,
        native_start_us=int(times[0]),native_end_us=int(times[-1]),largest_pose_gap_us=int(np.diff(times).max()))
def earliest(t,vs):
    # Explicit sliding evidence set; opposite or indeterminate measured row invalidates continuity.
    old=deque();last=None
    for tick,s in zip(t,vs):
        tick=int(tick);s=int(s)
        if s==2:old.clear();last=None;continue
        if s!=last:old.clear()
        while old and old[0]<tick-1_500_000:old.popleft()
        if old and old[0]<=tick-500_000:return dict(value=s,start_us=old[0],end_us=tick)
        old.append(tick);last=s
    return None
def run_session(task):
    root,key,parts=task
    pieces=[root/f'{key}_part{k}' for k in parts];pdf=[native_pose(x.with_suffix('.poses')) for x in pieces]
    jobs,XY=centers_from_pose(*pdf[0]);anchors=np.array([x[0] for x in jobs],dtype=np.int64)
    book=[];meta=[];new=[]
    for phase,(prefix,(t,pose)) in enumerate(zip(pieces,pdf)):
        assert len(t)==len(pose)
        states,info=classify(prefix.with_suffix('.scans'),t,pose,XY,anchors,phase)
        reports=[]
        for s in states:
            rr=[]
            for a,vals in enumerate(s.T):
                keep=(abs(t-anchors[a//4])<=2_000_000) if phase==0 else np.ones(len(t),bool)
                rr.append(earliest(t[keep],vals[keep]))
            reports.append(rr)
        book.append(reports);meta.append(info)
    for k,rad in enumerate(RADII):
        rows=[]
        for j,(tick,d) in enumerate(jobs):
            old=book[0][k][4*j:4*j+4];ret=book[1][k][4*j:4*j+4];arr=[(a['end_us'],a['value']) for a in ret if a]
            st=raw=None;known=0
            for tt,s in sorted(arr):
                known+=1
                if st is None and (s==1 or known==4):st=(tt-int(pdf[1][0][0]))/1e6
                if known==4:raw=(tt-int(pdf[1][0][0]))/1e6
            rows.append(dict(anchor_us=tick,range_m=d,centers=XY[4*j:4*j+4].tolist(),outbound=old,returning=ret,status_seconds=st,raw_seconds=raw))
        new.append(dict(log=key,parts=parts,rows=[len(p[0]) for p in pdf],bounds_us=[[int(p[0][0]),int(p[0][-1])] for p in pdf],
                        seconds_between_registered_segments=(int(pdf[1][0][0])-int(pdf[0][0][-1]))/1e6,
                        return_span_s=(int(pdf[1][0][-1])-int(pdf[1][0][0]))/1e6,jobs=rows))
    return key,new,meta
def numerical_same(a,b,where):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(where,a.keys(),b.keys())
        for k in a:numerical_same(a[k],b[k],where+'/'+str(k))
    elif isinstance(a,list):
        assert len(a)==len(b),where
        for k,(v,z) in enumerate(zip(a,b)):numerical_same(v,z,where+'/'+str(k))
    elif isinstance(a,float):
        assert np.isclose(a,b,rtol=0,atol=1e-9),(where,a,b)
    else:assert a==b,(where,a,b)
def aggr(routes):
    ct=Counter();head=[];fields=[];dead={str(t):dict(at_risk=0,status=0,raw=0) for t in (0,10,30,60)}
    for r in routes:
        for job in r['jobs']:
            s,u=job['status_seconds'],job['raw_seconds'];fields+=list(zip(job['outbound'],job['returning']))
            if u is not None:head.append(u-s);ct['both']+=1
            elif s is not None:ct['status_only']+=1
            else:ct['neither']+=1
            for t,entry in dead.items():
                at=int(t)
                if r['return_span_s']<at:continue
                entry['at_risk']+=1;entry['status']+=int(s is not None and s<=at);entry['raw']+=int(u is not None and u<=at)
    pairs=[(a,b) for a,b in fields if a and b]
    return dict(sessions=len(routes),jobs=len(fields)//4,fields=len(fields),initially_read=sum(a is not None for a,b in fields),
        fresh_on_return=sum(b is not None for a,b in fields),fresh_both_legs=len(pairs),same_value=sum(a['value']==b['value'] for a,b in pairs),
        different_value=sum(a['value']!=b['value'] for a,b in pairs),status_only=ct['status_only'],both=ct['both'],neither=ct['neither'],
        status_sooner_in_both=sum(x>0 for x in head),status_headstart_median_s=median(head) if head else None,completion_by_return_second=dead)
def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path,default=Path(os.environ.get('STATA_RETURN_CACHE','/tmp/semantic-stata-return')));a.add_argument('--workers',type=int,default=7);q=a.parse_args()
    files=json.load(open(P/'sources.json'));assert len(files)==28
    for v in files:
        f=q.cache/v['file'];assert f.stat().st_size==v['bytes'] and hsum(f)==v['sha256']
    reg=[r for r in json.load(open(P/'registry.json')) if r['eligible']];jobs=[(q.cache,r['log'],r['parts']) for r in reg];ref=json.load(open(P/'results.json'))
    with ProcessPoolExecutor(q.workers) as pp:views=list(pp.map(run_session,jobs))
    results={};counts={}
    for i,rad in enumerate(RADII):
        label=f'{rad:.2f}';routes=[r[1][i] for r in views];ann=json.load(open(P/f'receipts_{label}.json'))
        numerical_same(routes,ann,label+'/receipts')
        common=aggr(routes);numerical_same(common,ref[label]['total'],label+'/total')
        for r in routes:numerical_same(aggr([r]),ref[label]['by_route'][r['log']],label+'/'+r['log'])
        counts[label]={}
        for where in ('outbound','returning'):
            f=[b for r in routes for j in r['jobs'] for b in j[where]]
            counts[label][where]=dict(surface=sum(bool(x and x['value']==1) for x in f),clear=sum(bool(x and x['value']==0) for x in f),unresolved=sum(x is None for x in f))
        results[label]=common
    native={key:m for key,rr,m in views};mt=[m for a in native.values() for m in a]
    report=dict(raw_file_sha256s_verified=len(files),implementation='Independent world-coordinate Cartesian endpoint and ray traversal; every valid beam considered for every nontrivially eligible site. All three radii, all jobs, both legs.',
      per_session_native=native,total_posed_scans=sum(m['rows'] for m in mt),total_valid_beams=sum(m['valid_beams'] for m in mt),
      primary_and_sensitivity_counts=counts,reconstructed_aggregate=results,receipt_slots_rebuilt=3*2*len(reg)*40,
      summaries_checked=3*(1+len(reg)),all_agree=True)
    (P/'native_audit.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ('per_session_native','reconstructed_aggregate')})
if __name__=='__main__':main()
