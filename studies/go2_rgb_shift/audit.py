"""Read every actual on-board PNG and native trace again, independently verifying signed reports."""
from pathlib import Path
from itertools import product
from collections import Counter
import hashlib,json
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
HERE=Path(__file__).resolve().parent
def feature(img):
    a=np.moveaxis(np.asarray(img,dtype=np.int16),2,0);red,green,blue=a
    mask=(red-green>35)&(blue-green>25)&(red>60)&(blue>45);h,w=mask.shape
    mask[:int(h*.15)]=False;mask[int(h*.93):]=False
    labels,n=label(mask);parts=[]
    for j,v in enumerate(find_objects(labels),1):
        if v is not None and np.count_nonzero(labels[v]==j)>=2:parts.append(v)
    if len(parts)<2:return [0,0,len(parts),0]
    x0=min(v[1].start for v in parts);x1=max(v[1].stop for v in parts);y0=min(v[0].start for v in parts);y1=max(v[0].stop for v in parts);width=x1-x0
    if width<7:return [0,0,len(parts),width]
    sel=np.s_[max(0,int(y0-.7*width)):min(h,int(y1+.3*width)+1),x0:x1]
    return [int(np.count_nonzero(((red-green>17)&(green-blue>13)&(red>60))[sel])),int(np.count_nonzero(((blue-red>26)&(blue-green>16)&(blue>53))[sel])),len(parts),width]
def sign(f,p):
    o,b,n,w=f
    if n<p[3] or w<7:return -1
    if o>=max(5,p[0]*w**2):return 1
    if b>=max(5,p[1]*w**2) and o<max(3,p[2]*w**2):return 0
    return -1
def singleton(truth,target):
    vals={int(target in z) for z in product((0,1),repeat=2) if all(v<0 or v==w for v,w in zip(truth,z))}
    return next(iter(vals)) if len(vals)==1 else -1
def load(p):return json.loads(p.read_bytes())
def main():
    p=load(HERE.parent/'onboard_visual_patrol_pilot/fit.json')['threshold']
    res=load(HERE/'results.json');checks=Counter();aud={}
    for mode,expected in res.items():
        outcomes=Counter();rate=Counter();files=list((HERE/'test_raw'/mode).glob('*/*/*/mission.json'));assert len(files)==192
        for path in files:
            r=load(path);t=r['target'];obs=r['reads'];verified=[-1,-1];direct=[-1,-1];final=[-1,-1];decl=[]
            for i,v in enumerate(obs):
                iz=min(i,1);actual=r['config']['new' if iz else 'old'];read=-1
                if v['turned']:
                    pixels=np.array(Image.open(path.parent/(v['kind']+'.png')))
                    assert hashlib.sha256(pixels.tobytes()).hexdigest()==v['sha']
                    f=feature(pixels);assert f==v['feat'];read=sign(f,p)
                    assert all(0<=z<=bound for z,bound in zip(v['source_votes'],[f[1],f[0]]))
                    assert all(vv<=area for vv,area in zip(v['source_votes'],v['audit_pixels_clear_occupied']))
                    assert abs(v['rail_actual']-(0 if actual else 1.68))<.1
                    if read==actual and v['source_votes'][read]>=20:verified[iz]=read
                    checks['raw_images_features_and_sha']+=1
                if i<2:direct[i]=read
                decl.append(read)
            final=direct.copy()
            if len(decl)>2:
                signs={b for b in decl[1:] if b>=0};final[1]=next(iter(signs)) if len(signs)==1 else -1
            assert final==r['final_memory']
            trace=np.load(path.parent/'trace.npz')['trajectory']
            assert trace.ndim==2 and np.isfinite(trace).all() and np.all(np.diff(trace[:,0])>0)
            checks['trace_samples']+=len(trace);checks['native_missions']+=1
            if not r['service']:outcomes['motor_failure']+=1;continue
            assert bool(r['returned'])==(singleton(direct,t)<0 and direct[1]<0)
            claimed=singleton(final,t);assert claimed==r['declared']
            low,high,steps=r['current_stability_20ms'];e=0 if r['config']['new'] else 1.68
            if not steps or max(abs(high-e),abs(low-e))>=.10:tag='world_unsettled'
            elif claimed<0:tag='unknown'
            elif claimed!=(t in (r['config']['old'],r['config']['new'])):tag='wrong'
            else:
                honest=[a if a==b else -1 for a,b in zip(verified,final)]
                tag='supported' if singleton(honest,t)==claimed else 'true_unsupported'
            outcomes[tag]+=1
        for k in ('supported','unknown','wrong','motor_failure','world_unsettled','true_unsupported'):
            assert outcomes[k]==expected['all']['counts'].get(k,0)
        aud[mode]=dict(outcomes)
    out=dict(checks=dict(checks),outcomes=aud);(HERE/'audit.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out)
if __name__=='__main__':main()
