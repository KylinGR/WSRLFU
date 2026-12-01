"""Independently recount all current-view signatures and measured transfer charges in the 40 sealed arms."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import zlib
import numpy as np


def check(work,native,actual,destination):
    expected=json.loads(actual.read_bytes())['arms']
    jobs=json.loads((work/'actor'/'test_jobs.json').read_bytes())
    groups=[f'{task}_{status}_objects_familiar_scenes' for status in ('unfamiliar','familiar') for task in ('exploration','approaching')]
    tickets=[(i<2,t) for i,g in enumerate(groups) for t in jobs[g]]
    scenes=sorted({t[0] for _,t in tickets});observations={}
    for s in scenes:
        records=json.loads((native/'source_members'/(s+'.json')).read_bytes())
        observations[s]={k:r['bounding_boxes'] for k,r in records.items()}

    @lru_cache(maxsize=None)
    def price(path,bits,mode):
        arr=np.load(work/'actor'/'features'/path,allow_pickle=False)
        v=arr.astype(float);unit=np.asarray(v/np.linalg.norm(v),np.float32)
        if mode=='full':
            wire=unit.astype('<f4',copy=False).tobytes()
        else:
            block=unit.reshape(8,256).astype(float)
            limits=np.stack([block.min(1),block.max(1)],axis=1)
            widths=(limits[:,1]-limits[:,0])/(2**bits-1)
            codes=np.round((block-limits[:,:1])/np.where(widths[:,None]!=0,widths[:,None],1)).astype(np.uint8)
            c=codes.ravel()
            encoded=c if bits==8 else ((c[::2]<<4)|c[1::2])
            wire=encoded.tobytes()+limits.astype('<f4').tobytes()
            if mode!='naive':
                quantized=limits[:,:1]+widths[:,None]*codes
                lengths=np.stack([np.linalg.norm(block,axis=1),np.linalg.norm(block-quantized,axis=1)],axis=1)
                wire+=lengths.astype('<f8').tobytes()
        return 1+min(len(wire),len(zlib.compress(wire,6)))

    def above_threshold(a,b):
        sides=[max(0,min(a[k+2],b[k+2])-max(a[k],b[k])) for k in (0,1)]
        intersection=sides[0]*sides[1]
        first=(a[2]-a[0])*(a[3]-a[1]);second=(b[2]-b[0])*(b[3]-b[1])
        return intersection>.3*(first+second-intersection)
    checked=0
    for file in sorted((work/'traces').glob('*.gz')):
        mode,bb=file.stem.rsplit('-',2)[1:];b=int(bb)
        route=json.loads(gzip.decompress(file.read_bytes()))
        counters={'novel':Counter(),'familiar':Counter()}
        for (new,t),event in zip(tickets,route):
            c=counters['novel' if new else 'familiar'];s,_,target,_=t
            frame,decision,box=event['events'][-1]
            c['views']+=len(event['events']);c['jobs']+=1
            c['header_bytes']+=sum(price(k,b,mode) for k in event['headers'])
            c['fine_bytes']+=sum(price(k,b,'full') for k in event['purchases'])
            if decision=='OPEN':
                c['open']+=1
            else:
                rows=observations[s][frame];c['signed']+=1
                hits={int(r[4]) for r in rows if above_threshold(box,r)}
                status=('correct' if target in hits else 'other_name' if hits else
                        'unconfirmed_with_target' if any(int(r[4])==target for r in rows) else 'unconfirmed_without_target')
                c[status]+=1
            checked+=1
        for cohort,c in counters.items():
            fields=('correct','signed','open','views','jobs','other_name','unconfirmed_with_target','unconfirmed_without_target','header_bytes','fine_bytes')
            assert all(c[k]==expected[file.stem][cohort].get(k,0) for k in fields),(file.stem,cohort)
    dest={'annotated_dispatch_arm_outcomes_checked':checked,'source_scenes':len(scenes),
          'heldout_cohort_arm_cells':2*len(expected),'wire_prices_independently_serialized':price.cache_info().currsize}
    destination.write_text(json.dumps(dest,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','native','results','out'):p.add_argument(name,type=Path)
    a=p.parse_args();check(a.work,a.native,a.results,a.out)
