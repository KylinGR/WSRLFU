"""Independently decode the original HSR point labels and audit all dated receipts."""
import argparse
from collections import Counter,defaultdict
from hashlib import md5,sha256
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import math
import re

import numpy as np

HERE=Path(__file__).resolve().parent
HASH='76b5f6e899fe30d2d7830507e6d05410'


def decode(path):
    h=md5()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    assert h.hexdigest()==HASH
    native={}; sizes={}; raw_n=0
    with ZipFile(path) as z:
        by_name={e.filename:e for e in z.infolist()}
        pub=json.loads((HERE.parent/'obchange_reopened_positions'/'observations.json').read_bytes())
        for v in pub['visits'].values():
            room,day=v['room'],v['visit'];d=native[room,day]={}
            for s,descriptor in v['planes'].items():
                files=descriptor['members'];pc=files[0]
                raw=z.read(pc);head,xyz=raw.split(b'DATA binary\n',1)
                n=int(re.search(br'(?m)^POINTS\s+(\d+)',head).group(1))
                columns=re.search(br'(?m)^FIELDS\s+([^\n]+)',head).group(1).split()
                points=np.frombuffer(xyz,dtype='<f4',count=n*len(columns)).reshape(n,len(columns))[:,:3]
                assert all(np.isclose(coord,coord) or np.isnan(coord) for coord in points[0])
                by_label=defaultdict(list)
                gt=pc.replace('.pcd','_GT.anno')
                for row in (z.read(gt).decode().splitlines() if gt in by_name else []):
                    words=row.split()
                    if not words or 'true' in [w.lower() for w in words[1:]]: continue
                    inds=np.unique([int(w) for w in words[1:] if w.lower()!='false'])
                    xy=points[inds] if len(inds) else points[:0]
                    xy=xy[np.isfinite(xy).all(axis=1)]
                    if len(xy)>=32:by_label[words[0]].append(np.median(xy[:,:2].astype(float),axis=0))
                d[int(s)]={name for name,positions in by_label.items() if all(np.linalg.norm(a-b)<=.05 for a in positions for b in positions)}
                sizes[room,day,int(s)]=by_name[pc].compress_size+(by_name[gt].compress_size if gt in by_name else 0)
                raw_n+=1
    return native,sizes,raw_n


def audit(path):
    native,sizes,n=decode(path)
    all_runs=json.load(gzip.open(HERE/'traces.json.gz'))
    summary=json.loads((HERE/'results.json').read_bytes())
    receipts,dates,bounds,packs=0,0,0,0
    equal=Counter()
    for key,episodes in all_runs.items():
        h,mode,cap,arm=key.split('/')
        total=Counter()
        for episode in episodes:
            r=episode['room'];origin=episode['anchor'];group=episode['names']
            length=int(h[-1])+1
            for lag in range(length):
                view=group[0]['dates'][lag]['visit']
                scan=native[r,view]
                supplied=set(episode['opened'][lag]); requested=[]
                for target in group:
                    name=target['name'];s=target['dates'][lag]
                    opened=s['asked'];observed={p for p,names in scan.items() if name in names}
                    assert set(s['seen_in_audit'])==observed
                    assert len(opened)==len(set(opened)) and all(p in scan for p in opened)
                    assert len(opened)<=(1 if lag==0 else len(scan) if cap=='all' else int(cap))
                    requested.extend(opened)
                    delivery=set(opened) if mode=='cold' else supplied
                    if s['hit_plane'] is not None:
                        assert s['hit_plane'] in observed&delivery;receipts+=1
                    if lag and target['target']:
                        total['later_requests']+=1
                        total['later_observable']+=bool(observed)
                        total['later_signed']+=s['hit_plane'] is not None
                        total['gone_refuted_at_its_own_date']+=bool(observed) and s['answer']=='gone'
                        if s['answer']=='gone':assert not s['active_start']
                    dates+=1
                assert supplied==set(requested)
                packs_today=requested if mode=='cold' else supplied
                stored=episode['costs'][lag]
                assert stored.get('requests',0)==len(requested)
                assert stored.get('bundles',0)==len(packs_today)
                assert stored.get('bytes',0)==sum(sizes[r,view,p] for p in packs_today)
                packs+=1
            for target in group:
                old_view=native[r,origin]
                assert target['name'] in old_view[target['origin_plane']]
                if target['target']:
                    first=target['dates'][0]
                    assert first['hit_plane'] is None
                    total['matched_initial_miss']+=1
                    total['same_date_other_surface']+=bool(first['seen_in_audit'])
                bounds+=1
        for k,v in total.items(): assert v==summary['conditions'][key]['all'][k],(key,k)
    # Same signed tickets, not merely equal counts, in the primary shared control.
    def by_task(k):
        return {(e['room'],e['anchor'],j['name'],s['visit']):s for e in all_runs[k] for j in e['names'] if j['target'] for s in j['dates'][1:]}
    for lag in (2,3):
        a=by_task(f'H{lag}/shared/2/pending');b=by_task(f'H{lag}/shared/2/dormant')
        assert a.keys()==b.keys()
        cnt=Counter((v['answer']=='current',b[k]['answer']=='current') for k,v in a.items())
        equal[str(lag)]={str(k):v for k,v in cnt.items()}
    out={'source_md5':HASH,'decoded_native_pcd':n,'analysis_conditions':len(all_runs),
         'source_receipts_crosschecked':receipts,'dated_policy_records_crosschecked':dates,
         'origin_work_orders_across_arms_checked':bounds,'per_visit_cache_and_bytes_checks':packs,
         'shared_primary_signing_cross_tab':dict(equal),'public_summary_agrees_with_local_results':True}
    public={k:v for k,v in summary.items() if k!='case'}
    (HERE/'public_summary.json').write_text(json.dumps(public,indent=2,sort_keys=True)+'\n')
    (HERE/'verification.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path)
    print(audit(p.parse_args().archive))
