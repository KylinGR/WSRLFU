"""Evaluate frozen Hokuyo station choices against separately timed native depth photos."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import itertools
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'registered_ray_patrol'
sys.path.insert(0,str(PRIOR))
import depth_crosscheck as camera
from register import load, queries, pose
import source


def zref(votes):
    signs={v['sign'] for v in votes if v['sign']}
    if len(signs)>1: return 0,'conflicting_signs'
    if not signs: return 0,'no_decisive_sign'
    origins=[np.array(v['origin'][:2]) for v in votes if v['sign']]
    if any(np.linalg.norm(a-b)>=.25 for a,b in itertools.combinations(origins,2)):
        return next(iter(signs)),'determinate'
    return 0,'insufficient_distinct_stations'


def capture(meta, chunk):
    frames=camera.contents(meta,chunk)[1]
    return frames


def camera_lookup(point,index,when,poses,extrinsic,calibration,frames):
    if pose(np.array([when]),poses) is None: return dict(station=index,status='no_pose',sign=0)
    if camera.project(point,when,poses,extrinsic,calibration) is None: return dict(station=index,status='outside_view',sign=0)
    if index not in frames: return dict(station=index,status='no_timed_frame',sign=0)
    frame=frames[index]; pr=camera.project(point,frame[0],poses,extrinsic,calibration)
    if pr is None: return dict(station=index,status='outside_at_exposure',sign=0)
    v=camera.classify(pr,frame,calibration)
    return dict(station=index,origin=pr[2].tolist(),status='measured',time=frame[0],dt_s=abs(frame[0]-when),source_sha256=frame[2],sign=v['receipt'],valid_pixels=v['valid'],hit_pixels=v['support'],through_pixels=v['through'])


def reason_for_strict(reg,chosen):
    return ('regional_unknown' if not reg else 'selected_unknown' if not chosen else 'cross_station_conflict' if reg!=chosen else 'determinate')


def run(base,rawcache,workers):
    # The wrapped get persists original author byte ranges locally; no images enter the research tree.
    rawcache.mkdir(exist_ok=True,parents=True)
    original=source.get
    def cached(path,off,n):
        key=rawcache/f'{path}.{off}.{n}.bin'
        if not key.exists():
            fetched=original(path,off,n);temp=key.with_suffix('.part');temp.write_bytes(fetched);temp.replace(key)
        data=key.read_bytes();assert len(data)==n;return data
    source.get=cached
    schedule=json.loads((ROOT/'policies.json').read_text());reg=json.loads((base/'sampling.json').read_text());archive=zipfile.ZipFile(base/'truth.zip');old,_=load(base,'office1-1',reg['office1-1'],archive);targets=queries(old)
    assert len(targets)==84
    allrows=[];metadata={}
    for v in sorted(set(s['visit'] for s in schedule)):
        wanted=[s for s in schedule if s['visit']==v and s['eligible']]; metadata[v]=dict(eligible=len(wanted))
        if not wanted: continue
        local_path=rawcache/(v+'.json'); policy_hash=hashlib.sha256((ROOT/'policies.json').read_bytes()).hexdigest()
        if local_path.is_file():
            temp=json.loads(local_path.read_text()); assert temp['policy_sha256']==policy_hash; metadata[v]=temp['metadata'];allrows.extend(temp['rows']);continue
        stations,_=load(base,v,reg[v],archive)
        meta=json.loads((base/'indices'/(v+'.json')).read_text()); images,infos=camera.channels(meta)
        cal=camera.contents(meta,infos[0])[0][0];ext=camera.extrinsic(base,v,reg); poses=np.loadtxt(archive.open('per-sequence/'+v+'/groundtruth.txt'));assert np.all(np.diff(poses[:,0])>0)
        uses={};options=set()
        for line in wanted:
            early,late=line['stations']; duration=[stations[early]['t']-8,stations[late]['t']+8]
            ids=[i for i,s in stations.items() if i in (early,late) or i%2==1 and duration[0]<=s['t']<=duration[1]]
            uses[line['query']]=ids
            for i in ids:
                if camera.project(targets[line['query']]['x'],stations[i]['t'],poses,ext,cal) is not None: options.add(i)
        chunks=[c for c in images if any(c['a']-.085<=stations[j]['t']<=c['b']+.085 for j in options)]
        print(v,'options',len(options),'native chunks',len(chunks),'MB',round(sum(c['size'] for c in chunks)/1e6,1),flush=True)
        # Retain only the closest frame for each station to bound memory for large sequences.
        frames={}
        with ThreadPoolExecutor(workers) as pool:
            for group in pool.map(partial(capture,meta),chunks):
                for fr in group:
                    for j in options:
                        t=stations[j]['t'];dt=abs(fr[0]-t)
                        if dt<=.08 and (j not in frames or dt<abs(frames[j][0]-t)): frames[j]=fr
        assert len(frames)==len({f[2] for f in frames.values()})
        details=[]
        for line in wanted:
            q=line['query'];a,b=line['stations'];allv=[camera_lookup(targets[q]['x'],i,stations[i]['t'],poses,ext,cal,frames) for i in uses[q]]
            audits=[o for o in allv if o['station']%2]; paid=[next(o for o in allv if o['station']==j) for j in (a,b)]
            ref,reason=zref(audits);strict=[ref if ref and ref==n['sign'] else 0 for n in paid]
            details.append(dict(visit=v,query=q,source_count=len(allv),audit=audits,paid=paid,regional=ref,regional_reason=reason,strict=strict,strict_reason=[reason_for_strict(ref,n['sign']) for n in paid]))
        metadata[v].update(options=len(options),frames=len(frames),chunks=len(chunks),native_chunk_bytes=sum(c['size'] for c in chunks),native_index_sha256=meta['footer_sha256'],image_shape=list(cal[:2]))
        source.write(local_path,dict(policy_sha256=policy_hash,rows=details,metadata=metadata[v]))
        allrows.extend(details)
    source.write(ROOT/'observations.json',dict(rows=allrows,metadata=metadata))
    source.write(ROOT/'source_manifest.json',dict(public_revision=source.REV,source_ranges=[dict(key=x.name,size=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in sorted(rawcache.glob('*.bin'))]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('rawcache',type=Path);p.add_argument('--workers',type=int,default=24);a=p.parse_args();run(a.base,a.rawcache,a.workers)
