"""Counterfactual scan activation on the same recorded office trajectory."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
RAY=HERE.parent/'registered_ray_patrol'
OFFICE=HERE.parent/'office_cross_sensor_policy'
sys.path.insert(0,str(RAY))
import register
import source


def read(p):
    return json.loads(p.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')


def plan(base):
    reg=read(base/'sampling.json')
    rows=[r for r in read(OFFICE/'policies.json') if r['eligible']]
    appointments=[]
    for visit in sorted({r['visit'] for r in rows}):
        with ZipFile(base/'truth.zip') as z:
            stations,_=register.load(base,visit,reg[visit],z)
        meta=read(base/'indices'/(visit+'.json'))
        chunks=[c for c in meta['chunks'] if c['laser']]
        for row in [r for r in rows if r['visit']==visit]:
            station=row['stations'][row['methods']['paired']['choice']]
            t=stations[station]['t']
            for delay in (0,4,12):
                requested=t+delay
                candidates=set()
                if delay and min(c['a'] for c in chunks)<=requested<=max(c['b'] for c in chunks):
                    for target in requested+np.array([-.09,0.,.09]):
                        overlaps={c['pos'] for c in chunks if c['a']-.16<=target<=c['b']+.16}
                        closest=sorted(chunks,key=lambda c:abs((c['a']+c['b'])/2-target))[:3]
                        candidates.update(overlaps|{c['pos'] for c in closest})
                appointments.append(dict(visit=visit,query=row['query'],station=station,delay=delay,
                                         base_time=t,request_time=requested,chunks=sorted(candidates)))
    write(HERE/'schedule.json',appointments)
    print(len(appointments),'frozen timestamp choices',flush=True)


def acquire(base, extra, workers):
    olds=read(HERE/'schedule.json')
    jobs={(r['visit'],n) for r in olds for n in r['chunks']}
    metadata={v:read(base/'indices'/(v+'.json')) for v,_ in jobs}
    index={v:{c['pos']:c for c in m['chunks']} for v,m in metadata.items()}
    def get(job):
        visit,n=job
        rel=Path(visit)/(str(n)+'.json.gz')
        if (base/'chunks'/rel).exists() or (extra/rel).exists():
            return
        target=extra/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        packet=source.read_chunk(metadata[visit],index[visit][n])
        temp=target.with_suffix('.partial')
        temp.write_bytes(gzip.compress(json.dumps(packet,separators=(',',':')).encode(),compresslevel=2))
        temp.replace(target)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get,sorted(jobs)))
    print(len(jobs),'distinct original chunk requests',flush=True)


def poses(z,visit):
    all_poses=np.loadtxt(z.open('per-sequence/'+visit+'/groundtruth.txt'))
    nondup=np.r_[True,np.diff(all_poses[:,0])!=0]
    bad=np.unique(all_poses[1:,0][(~nondup[1:]) & np.any(all_poses[1:]!=all_poses[:-1],axis=1)])
    return all_poses[nondup & ~np.isin(all_poses[:,0],bad)]


def score(base,extra):
    reg=read(base/'sampling.json')
    schedule=read(HERE/'schedule.json')
    controls={(r['visit'],r['query']):r for r in read(OFFICE/'policies.json') if r['eligible']}
    refs={(r['visit'],r['query']):r for r in read(OFFICE/'observations.json')['rows']}
    rows=[]
    with ZipFile(base/'truth.zip') as z:
        historic,_=register.load(base,'office1-1',reg['office1-1'],z)
        qs=register.queries(historic)
        for visit in sorted(set(r['visit'] for r in schedule)):
            track=poses(z,visit)
            now,info=register.load(base,visit,reg[visit],z)
            ext=info['laser_extrinsic']
            packets={}
            for node in [r for r in schedule if r['visit']==visit]:
                key=node['station'],node['delay']
                if key not in packets:
                    if not node['delay']:
                        packets[key]=now[node['station']],'recorded'
                    elif not node['chunks']:
                        packets[key]=None,'beyond_recording'
                    else:
                        scans={}
                        for n in node['chunks']:
                            rel=Path(visit)/(str(n)+'.json.gz')
                            f=base/'chunks'/rel
                            if not f.exists():f=extra/rel
                            for s in json.loads(gzip.decompress(f.read_bytes()))['laser']:
                                scans[s['payload_sha256']]=s
                        sweeps=[]
                        for t in node['request_time']+np.array([-.09,0.,.09]):
                            if not scans:break
                            s=min(scans.values(),key=lambda s:abs(s['time']-t))
                            if abs(s['time']-t)>.06:break
                            sh=register.rays(s,track,ext)
                            if sh is None:break
                            sweeps.append(sh)
                        if len(set(s['sha'] for s in sweeps))<3:
                            packets[key]=None,'invalid_sweeps_or_pose'
                        else:
                            mid=sweeps[1];center=np.argmin(np.abs(mid['a']))
                            packets[key]=dict(t=mid['time'],o=mid['o'][center],shots=sweeps),'recorded'
                current,status=packets[key]
                out=dict(visit=visit,query=node['query'],station=node['station'],delay=node['delay'],status=status,
                         depth_reference=refs[visit,node['query']]['regional'],signs=[0]*3)
                if current:
                    point=qs[node['query']]
                    signs=register.receipts({0:current},[point])[0][0][:,0].tolist()
                    candidate=[a['time'] for a in refs[visit,node['query']]['audit'] if a.get('time') and a['sign'] and a['status']=='measured']
                    out.update(signs=signs,actual_delay=current['t']-node['base_time'],source_time=current['t'],
                               displacement=float(np.linalg.norm(current['o']-now[node['station']]['o'])),
                               nearest_adjudicating_depth_seconds=min((abs(current['t']-t) for t in candidate),default=None),
                               scan_ids=[s['sha'] for s in current['shots']])
                if node['delay']==0:
                    assert out['signs'][0]==controls[visit,node['query']]['methods']['paired']['sign']
                rows.append(out)
    write(HERE/'receipts.json',rows)
    out={}
    baseline={(r['visit'],r['query']):r for r in rows if r['delay']==0}
    for scope in ['all',*sorted(set(r['visit'] for r in rows))]:
        for delay in (0,4,12):
            group=[r for r in rows if (scope=='all' or r['visit']==scope) and r['delay']==delay]
            metrics={};active=[r for r in group if r['status']=='recorded']
            for margin in range(3):
                t=Counter();corr=Counter()
                for r in group:
                    pre=baseline[r['visit'],r['query']]['signs'][margin];post=r['signs'][margin]
                    t[f'{pre}/{post}']+=1
                    cat='withheld' if not post else 'unverified' if not r['depth_reference'] else 'corroborated' if r['depth_reference']==post else 'opposed'
                    corr[cat]+=1
                metrics[margin]=dict(transitions=t,depth=corr)
            out[f'{scope}/{delay}']=dict(n=len(group),acquisition=Counter(r['status'] for r in group),metrics=metrics,
                    mean_delay=np.mean([r['actual_delay'] for r in active]).item() if active else None,
                    mean_displacement=np.mean([r['displacement'] for r in active]).item() if active else None)
    write(HERE/'public_summary.json',out)
    print({k:v for k,v in out.items() if k.startswith('all/')},flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage',choices=('plan','acquire','score'));ap.add_argument('cache',type=Path)
    ap.add_argument('extra',type=Path);ap.add_argument('--workers',type=int,default=32)
    a=ap.parse_args()
    if a.stage=='plan':plan(a.cache)
    if a.stage=='acquire':acquire(a.cache,a.extra,a.workers)
    if a.stage=='score':score(a.cache,a.extra)
