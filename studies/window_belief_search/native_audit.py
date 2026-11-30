"""Independent remeasurement of all purchased photographic files, native class twins and online decisions."""
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
import hashlib,json
import numpy as np
from scipy.ndimage import label
from PIL import Image
HERE=Path(__file__).resolve().parent
def measure(pixels):
    red,green,blue=np.moveaxis(pixels.astype(np.int16),-1,0);h,w=red.shape
    mask=(red-green>35)&(blue-green>25)&(red>60)&(blue>45)
    mask[:int(h*.15)]=False;mask[int(h*.93):]=False
    ids,n=label(mask);bins=np.bincount(ids.ravel(),minlength=n+1)
    active=np.where(bins[1:]>=2)[0]+1;num=len(active)
    if not num:return [0,0,0,0,0]
    y,x=np.nonzero(np.isin(ids,active));l=x.min();r=x.max()+1
    if num==1:
        bounds=np.s_[max(0,y.min()-10):min(h,y.max()+1+12),max(0,l-3):min(w,r+18)];span=0
        blue_roi=(blue-red>26)&(blue-green>12)&(blue>50)
    else:
        span=r-l
        if span<7:return [0,0,num,int(span),0] # a narrow multi-marker view has zero width-qualified RGB
        bounds=np.s_[max(0,int(y.min()-.7*span)):min(h,int(y.max()+1+.3*span)+1),l:r]
        blue_roi=(blue-red>26)&(blue-green>16)&(blue>53)
    orange=(red-green>24)&(green-blue>13)&(red>59);drum=(green-red>25)&(green-blue>17)&(green>49)
    return [int(v[bounds].sum()) for v in (orange,drum)]+[num,int(span),int(blue_roi[bounds].sum())]
def visibility(f):
    a,b,n,w,v=f
    return int((v>=15 if n==1 else n>=2 and w>=7 and v>=max(7,.022*w*w)))
def report(f):
    a,b,n,w,v=f
    if not n:return -1
    if n==1:floor=12;margin=8
    elif w>=7:floor=max(12,.035*w*w);margin=max(8,.025*w*w)
    else:return -1
    return int(b>a) if max(a,b)>=floor and abs(a-b)>=margin else -1
def motions(p):
    with np.load(p/'motion.npz') as z:return tuple(hashlib.sha256(z[k].tobytes()).hexdigest() for k in ('track','carriage'))
def main():
    plans=json.loads((HERE/'plans.json').read_bytes())['0.875'];stats=Counter();issues=[];memo={}
    def check(cond,key,source):
        stats[key+'_examined']+=1
        if cond:stats[key+'_pass']+=1
        elif len(issues)<64:issues.append([key,str(source)])
    for i,lead in product(range(72),(8,31)):
        branch={}
        for t,name in product((0,1),('pass','wait','descend','s_pass','s_wait','s_descend')):
            p=HERE/'test_raw'/f'{i:03d}'/f'{lead}_{t}'/name
            row=json.loads((p/'episode.json').read_bytes());views={v['kind']:v for v in row['receipts']}
            branch[(t,name)]=(views,motions(p),row)
            for v in views.values():
                if not v['turned']:continue
                image=np.array(Image.open(p/(v['kind']+'.png')));digest=hashlib.sha256(image.tobytes()).hexdigest()
                check(digest==v['raw_sha'],'native_rgb_digest',p)
                if digest not in memo:memo[digest]=measure(image)
                check(memo[digest]==v['f'],'cold_rgb_features',p)
                if v['kind'] in ('initial','front','side'):
                    check(sum(v['source_pixels'][:2])==0,'before_cargo_mesh',p)
                    check(v['time']<row['decision']+lead,'before_release',p)
            if 'cargo' in views:
                src=views['cargo'];j=report(src['f']);stats['final_read']+=1
                if j>=0:
                    stats['final_emitted_symbol']+=1
                    if j!=t:stats['wrong_rgb_symbol']+=1
                    if j==t and src['source_pixels'][j]>=20 and abs(src['rail'])<.1:stats['correct_source_symbol']+=1
            if i<18:
                for ctrl in plans:
                    if ctrl not in ('exact_signed','exact_forecast','pouct4096_signed','pouct4096_forecast'):continue
                    root=f'{lead}/{visibility(views["front"]["f"])}';plan=plans[ctrl];a=plan.get(root,'pass');h=root
                    if a=='side':
                        if 'side' not in views:continue
                        h+='/side/'+str(visibility(views['side']['f']));cont=plan.get(h,'pass');tag='s_'+cont
                    else:cont=tag=a
                    if tag!=name:continue
                    pred=(-1,0,1)[('unknown','carton','drum').index(plan.get(h+'/'+cont+'/'+str(report(views['cargo']['f']) if 'cargo' in views else -1),'unknown'))]
                    path=HERE/'online_raw'/f'{i:03d}'/f'{lead}_{t}'/ctrl
                    online=json.loads((path/'episode.json').read_bytes())
                    check(online['first']==a and online['continuation']==cont and online['declared']==(pred if online['completed'] else -1),'native_online_policy',path)
                    check(online['time']==row['time'] and online['receipts']==row['receipts'] and online['events']==row['events'] and motions(path)==branch[(t,name)][1],'native_online_exact_path',path)
        for name in ('pass','wait','descend','s_pass','s_wait','s_descend'):
            v0,m0,r0=branch[0,name];v1,m1,r1=branch[1,name]
            for j in ('initial','front','side') if name.startswith('s_') else ('initial','front'):
                check(j in v0 and j in v1 and v0[j]['turned'] and v1[j]['turned'] and v0[j]['raw_sha']==v1[j]['raw_sha'],'paired_type_'+j,(i,lead,name))
            check(m0==m1 and r0['events']==r1['events'] and r0['time']==r1['time'],'paired_type_native_motion',(i,lead,name))
        for t in (0,1):
            prefix=lambda r:[(v['kind'],v['raw_sha']) for v in r[0].values() if v['kind'] in ('initial','front')]
            check(len({tuple(prefix(branch[t,name])) for name in ('pass','wait','descend','s_pass','s_wait','s_descend')})==1,'same_world_all_root_images',(i,lead,t))
            check(len({branch[t,name][0].get('side',{}).get('raw_sha') for name in ('s_pass','s_wait','s_descend')})==1,'same_world_all_side_images',(i,lead,t))
    out=dict(numbers=dict(stats),first_discrepancies=issues,unique_arrays=len(memo))
    (HERE/'audit.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
