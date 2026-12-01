"""Test causal visual aliasing of distinct berth states under two temporal work orders."""
import argparse
from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'go2_rgb_shift'))
from analyze import status,sign
from scipy.ndimage import label,find_objects

# The original frozen image vote rule, isolated from its MuJoCo runtime.
def crop(im):
    R,G,B=np.moveaxis(im.astype(float),2,0);h,w=R.shape
    mag=(R-G>35)&(B-G>25)&(R>60)&(B>45)
    mag[:int(.15*h)]=False;mag[int(.93*h):]=False
    lab,n=label(mag);parts=[]
    for i,sl in enumerate(find_objects(lab),1):
        if sl is not None and np.count_nonzero(lab[sl]==i)>=2:parts.append(sl)
    clip=np.zeros_like(mag)
    if len(parts)>=2:
        x=min(q[1].start for q in parts);X=max(q[1].stop for q in parts);y=min(q[0].start for q in parts);Y=max(q[0].stop for q in parts);span=X-x
        if span>=7:clip[max(0,int(y-.7*span)):min(h,int(Y+.30*span)+1),x:X]=True
    return [clip&(B-R>26)&(B-G>16)&(B>53),clip&(R-G>17)&(G-B>13)&(R>60)]


def record(file):
    r=json.loads(file.read_bytes())
    for reading in r['reads']:
        if not reading['turned']:continue
        rgb=np.array(Image.open(file.parent/(reading['kind']+'.png')).convert('RGB'))
        assert hashlib.sha256(rgb.tobytes()).hexdigest()==reading['sha']
        clear,occupied=crop(rgb)
        assert [int(occupied.sum()),int(clear.sum())]==reading['feat'][:2]
    return r

def summarize(root):
    allcounts=defaultdict(Counter);raw=[]
    for mode in ('normal','texture','mount','dim'):
        for layout in sorted((root/mode).iterdir()):
            for old in (0,1):
                rows={(new,target):record(layout/f'w{2*old+new}'/f't{target}'/'mission.json') for new in (0,1) for target in (0,1)}
                first=rows[0,0];second=rows[1,0]
                first2=lambda r:[k for k in r['reads'] if k['kind'] in ('historical','balcony')]
                def attr(r,key):return [v.get(key) if v['turned'] else None for v in first2(r)]
                for a in rows.values():assert len(first2(a))==2 and all(t['turned'] for t in first2(a))
                def signed(r):return [sign(v['feat']) for v in first2(r)]
                same_by_target={}
                stats_by_target={}
                for target in (0,1):
                    rr=[rows[new,target] for new in (0,1)];u,v=rr
                    pics=attr(u,'sha')==attr(v,'sha');feature=attr(u,'feat')==attr(v,'feat')
                    assert not pics or feature
                    times=attr(u,'time')==attr(v,'time');poses=attr(u,'base')==attr(v,'base')
                    same_by_target[target]=dict(all=True,pixel=pics,pixel_time=pics and times,pixel_time_pose=pics and times and poses,
                                                features=feature,signs=signed(u)==signed(v))
                    answers=[int(target in (old,new)) for new in (0,1)]
                    stable=len(set(answers))==1
                    assert stable==(target==old)
                    stats_by_target[target]=dict(returned=sum(r['returned'] for r in rr),supported=sum(status(r,'source_votes')=='supported' for r in rr),
                                                 unknown=sum(r['declared']<0 for r in rr),elapsed_sum=sum(r['elapsed'] for r in rr),
                                                 observed_purchases=sum(sum(v['turned'] for v in r['reads']) for r in rr))
                same_orders=all(attr(rows[new,0],'sha')==attr(rows[new,1],'sha') for new in (0,1))
                for level in same_by_target[0]:
                    for target in (0,1):
                        if not same_by_target[target][level]:continue
                        tag='stable_query' if target==old else 'sensitive_query'
                        stat=allcounts[f'{mode}/{level}/{tag}'];stat['pairs']+=1;stat.update(stats_by_target[target])
                    if all(same_by_target[t][level] for t in (0,1)):
                        stat=allcounts[f'{mode}/{level}/joint'];stat['pairs']+=1
                        stat['common_observation_across_orders']+=same_orders
                        for t in (0,1):
                            prefix='stable_query' if t==old else 'sensitive_query'
                            for k,x in stats_by_target[t].items():stat[f'{prefix}/{k}']+=x
                raw.append(dict(mode=mode,layout=layout.name,old=old,same_by_work_order=same_by_target,across_orders_pixels=same_orders,orders=stats_by_target))
    return dict(arms=allcounts,pairs=raw)
if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('root',type=Path);pa.add_argument('out',type=Path)
    a=pa.parse_args();out=summarize(a.root);a.out.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
