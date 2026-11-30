"""Direct native-frame, surveyed geometry and opportunity audit. No scorer, actor or detector modules are imported."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse,gzip,hashlib,json,math,re
import numpy as np

H=Path(__file__).resolve().parent
Q={'local_left':('L','R','M'),'local_right':('R','L','M'),
   'away_left':('M','L','R'),'away_right':('M','R','L')}
def raw(f,loc):
    f.seek(loc[0]);data=f.read(loc[1]);assert len(data)==loc[1];return data
def masks(data):
    lines=[v for v in data.splitlines() if v.strip() and not v.startswith(b'#')]
    num=int(lines[0]);ids={int(item.split()[0]):item.split()[1].decode().lower() for item in lines[1:num+1]}
    mat=np.fromstring(b' '.join(lines[num+1:]),sep=' ',dtype=np.int32).reshape(len(lines)-num-1,-1)
    im=mat.T[::-1]
    if im.shape[1]==244:im=im[:,2:-2]
    assert im.shape==(320,240)
    pix=0;ps=[]
    for k,v in ids.items():
        if re.sub(r'_\d+$','',v)!='chair':continue
        y,x=np.where(im&(1<<k));pix+=len(x)
        if len(x)>=256 and x.max()-x.min()+1>=12 and y.max()-y.min()+1>=12:
            ps.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
    total=int((im!=0).sum());return ('P' if ps else 'N' if pix==0 and total>=im.size/4 else 'I'),ps
def intersect(x,y):
    lo=np.maximum(x[:2],y[:2]);hi=np.minimum(x[2:],y[2:]);a=float(np.maximum(0,hi-lo).prod())
    return a/max(1,np.prod(np.subtract(x[2:],x[:2]))+np.prod(np.subtract(y[2:],y[:2]))-a)
def main():
    a=argparse.ArgumentParser();a.add_argument('tar',type=Path);args=a.parse_args()
    reg=json.loads((H/'geometry.json').read_bytes());res=json.loads((H/'results.json').read_bytes())
    jobs={j['id']:j for j in reg['jobs'] if j['home'] in ('pare','rx2','sarmis')};frames={};gold={};angles=defaultdict(list)
    bounds=defaultdict(list);checks=Counter(); homes=Counter();timestamps=[]
    with args.tar.open('rb') as f:
        for k,j in jobs.items():
            route=j['poses'];p=np.array([v[1:3] for v in route]);s=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            net=float(np.linalg.norm(p[-1]-p[0]));assert abs(net-j['net_m'])<1e-8 and net>=.45 and abs(s-j['path_m'])<1e-8
            assert all(y[0]>x[0] and .0<(y[4]-x[4])/1e7<=1.5 for x,y in zip(route,route[1:]))
            bounds[j['sequence']].append((j['start'],j['end']));homes[j['home']]+=1
            for t,n in j['views'].items():
                rgb=raw(f,n['im']);assert rgb.startswith(b'\x89PNG')
                frames[k,t]=hashlib.sha256(rgb).hexdigest();gold[k,t]=masks(raw(f,n['gold']))
                d=n['pose'][3]-j['views']['F']['pose'][3]
                angles[t].append(math.degrees(math.atan2(math.sin(d),math.cos(d))))
            timestamps.append((max(j['views'][t]['t'] for t in 'FLR')-min(j['views'][t]['t'] for t in 'FLR'))/1e7)
    for b in bounds.values():
        b.sort();assert all(x[1]<y[0] for x,y in zip(b,b[1:]))
    saved=json.loads((H/'gold.json').read_bytes())
    for (k,t),(truth,box) in gold.items():
        s=saved[k][t];assert truth==s['ref'] and sorted(box)==sorted(b[:4] for b in s['qualifying'])
    counts=defaultdict(Counter);ledger={}; alternatives=Counter();witnesses=[]
    for p in sorted(H.glob('live_*.jsonl.gz')):
        for l in gzip.open(p,'rt'):
            r=json.loads(l);k=r['id'];q=r['q'];name=r['policy'];calls=r['purchased'];j=jobs[k]
            assert calls[0]=='F' and len(calls)==len(set(calls)) and set(calls)<=set('FLRM')
            assert all(t!='M' for t in calls[:-1]) and r['query_views']==calls[1:]
            assert r['meters']==(j['path_m'] if 'M' in calls else 0.)
            assert None not in (k,name,q) and (k,name,q) not in ledger
            bits={};good={}
            for t in calls:
                o=r['readings'][t];assert o['rgb_sha256']==frames[k,t]
                b='P' if o['score']>=.7 else 'N' if o['score']<=.2 else 'U';bits[t]=b
                truth,boxes=gold[k,t]
                good[t]=(b=='N' and truth=='N') or (b=='P' and truth=='P' and any(intersect(o['box'],bb)>=.3 for bb in boxes))
                checks['read_events_against_exact_native_rgb_hash']+=1
            required=[];ans='none'
            for t in Q[q]:
                if bits.get(t) not in ('P','N'):ans=None;break
                required.append(t)
                if bits[t]=='P':ans=t;break
            if r['response'] is None:status='deferred';assert not r['certificate']
            else:
                assert ans==r['response'] and required==r['certificate'];status='earned' if all(good[t] for t in required) else 'unsupported'
            c=counts[name];c[status]+=1;c['trials']+=1;c['reads']+=len(calls);c['m']+=r['meters'];c['moved']+=r['meters']>0
            c['loss']+=len(calls)+2*r['meters']+{'earned':0,'unsupported':20,'deferred':12}[status]
            ledger[k,name,q]=(r,status);checks['source_certificates_checked']+=1
    for n,c in counts.items():
        for f in ('earned','unsupported','deferred','reads','m','moved','loss'):assert abs(c[f]/c['trials']-res['status'][n][f])<1e-8,(n,f)
    for k in sorted(jobs):
        for side in ('left','right'):
            (a,x),(b,y)=[ledger[k,'contingent',z+'_'+side] for z in ('local','away')]
            assert a['readings']['F']==b['readings']['F']
            if a['meters']!=b['meters']:
                alternatives[x+'→'+y]+=1
                if x==y=='earned':
                    witnesses.append(dict(id=k,near_question=a['q'],away_question=b['q'],near_response=a['response'],away_response=b['response'],
                        near_cameras=a['purchased'],away_cameras=b['purchased'],path_m=jobs[k]['path_m'],net_m=jobs[k]['net_m'],
                        source_s=jobs[k]['source_s'],raw_stamps={t:n['t'] for t,n in jobs[k]['views'].items()}))
    out=dict(source_mask_and_rgb_pairs=len(frames),distinct_rgb_bytes=len(set(frames.values())),nonoverlapping_routes=len(jobs),
      eligible_recordings=len(bounds),home=homes,checks=checks,max_origin_camera_skew_s=max(timestamps),
      side_azimuth_deg={t:np.quantile(angles[t],[0,.5,1]).tolist() for t in 'LR'},
      ledger=counts,contingent_switched_position_support_pairs=alternatives,both_supported_position_switches=witnesses)
    (H/'audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['checks'],out['both_supported_position_switches'])
if __name__=='__main__':main()
