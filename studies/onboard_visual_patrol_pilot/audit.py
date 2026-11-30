"""Reconstruct image observations, causal route decisions, supports, and elevator transport from saved native trials."""
import hashlib,json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
HERE=Path(__file__).resolve().parent
NAMES=('selective','always','no_return','carry','bayes','truth_bayes')
def features(im):
    red,green,blue=np.moveaxis(im.astype(float),2,0);h,w=red.shape
    mask=(red>60)&(blue>45)&(red-green>35)&(blue-green>25);mask[:int(h*.15),:]=False;mask[int(h*.93):,:]=False
    lab,n=label(mask);groups=[]
    for i in range(1,n+1):
        y,x=np.nonzero(lab==i)
        if len(y)>=2:groups.extend([(int(x.min()),int(y.min())),(int(x.max())+1,int(y.max())+1)])
    if len(groups)<4:return [0,0,len(groups)//2,0]
    u,v=np.array(groups).T;wid=int(u.max()-u.min())
    if wid<7:return [0,0,len(groups)//2,wid]
    y,x=np.indices((h,w));rect=(x>=u.min())&(x<u.max())&(y>=max(0,int(v.min()-.7*wid)))&(y<min(h,int(v.max()+.30*wid)+1))
    return [int((rect&(red-green>17)&(green-blue>13)&(red>60)).sum()),int((rect&(blue-red>26)&(blue-green>16)&(blue>53)).sum()),len(groups)//2,wid]
def get_sign(f,t):
    o,b,n,w=f;ap,bp,eps,m=t
    if n<m or w<7:return -1
    if o>=max(5,ap*w*w):return 1
    if b>=max(5,bp*w*w) and o<max(3,eps*w*w):return 0
    return -1
def distance_code(f,t):
    s=get_sign(f,t)
    return min(2,f[2]) if s==-1 else 3+2*s+int(f[1-s]/max(1,f[3]**2)>=.14)
def solve_bayes(fit,observed,price_evidence):
    target=[distance_code(f,fit['threshold']) for f in observed];train=fit['bank'];counts=Counter((v['old'],v['current']) for v in train)
    w=[]
    for b in train:
        mass=.25/counts[(b['old'],b['current'])]
        for x,y in zip(target[:2],b['code'][:2]):
            mass*=1 if x==y else .33 if max(x,y)<3 else .45 if (max(x,y) in (3,4) and min(x,y)>=3) or min(x,y)>=5 else .04
        w.append(mass)
    w=np.asarray(w);w/=w.sum()
    def best(prob,sg):
        options={-1:80.}
        for claim in (0,1):
            bad=[not(b['current']==claim and (not price_evidence or any(claim==s and b['valid'][j] for j,s in enumerate(sg)))) for b in train]
            options[claim]=120*float(np.sum(prob*np.asarray(bad)))
        a=min(options,key=lambda a:(round(options[a],10),a));return a,options[a]
    sg=[get_sign(observed[1],fit['threshold'])];direct,d=best(w,sg);ret=fit['trip_price']
    for key in range(7):
        prob=np.array([b['code'][2]==key for b in train])*w;z=prob.sum()
        if z:
            prob/=z;ret+=z*best(prob,sg+[(-1 if key<3 else int(key>=5))])[1]
    go=ret<d
    if len(observed)==3 and go:
        match=np.array([b['code'][2]==target[2] for b in train])
        if match.any():v=w*match
        else:
            late=target[2];v=w*np.asarray([1 if b['code'][2]==late else .33 if max(b['code'][2],late)<3 else .45 if (min(b['code'][2],late)>=5 or min(b['code'][2],late)>=3 and max(b['code'][2],late)<=4) else .04 for b in train])
        direct=best(v/v.sum(),sg+[get_sign(observed[2],fit['threshold'])])[0]
    return go,direct
def main():
    fit=json.loads((HERE/'fit.json').read_text());primary=json.loads((HERE/'results.json').read_text());published=defaultdict(Counter);data={}
    count=Counter();support=[];failures=[];pairs=defaultdict(list);max_motion_speed=0.
    for path in sorted((HERE/'test_raw').glob('*/*/*/mission.json')):
        r=json.loads(path.read_text());c=r['config'];name=r['policy'];key=(c['i'],c['world']);data[(*key,name)]=r;count['missions']+=1
        try:
            for obs in r['reads']:
                if not obs['turned']:continue
                im=np.asarray(Image.open(path.parent/(obs['kind']+'.png')).convert('RGB'));assert hashlib.sha256(im.tobytes()).hexdigest()==obs['sha']
                assert features(im)==obs['feat'];count['raw_png_and_rgb_features']+=1
            obs=[z['feat'] for z in r['reads']];s=[get_sign(f,fit['threshold']) for f in obs]
            if len(s)>=2:
                pairs[key].append(tuple(q['sha'] for q in r['reads'][:2]))
                if name in ('bayes','truth_bayes'):go,a=solve_bayes(fit,obs,name=='bayes')
                else:
                    go=name=='always' or name=='selective' and s[1]<0
                    a=s[2] if len(s)==3 else s[0] if name=='carry' and s[1]<0 else s[1]
                assert r['returned']==go
                if r['service']:assert a==r['declared']
                count['route_choices_rebuilt']+=1
            tr=np.load(path.parent/'trace.npz')['trajectory']
            assert np.all(np.diff(tr[:,0])>0) and np.all(np.isfinite(tr));count['native_track_samples']+=len(tr)
            e=r['events'];starts=[x for x in e if x['event'].endswith('_transport_start')];ends=[x for x in e if x['event'].endswith('_transport_end')]
            if r['service']:
                assert len(starts)==len(ends)==(3 if r['returned'] else 1)
            for st,en in zip(starts,ends):
                sel=tr[(tr[:,0]>st['time'])&(tr[:,0]<en['time'])&(np.abs(tr[:,16])>.20)]
                assert len(sel)>0
                support.append(float(np.mean(sel[:,19]>0)));count['completed_lift_legs_checked']+=1
            dt=np.diff(tr[:,0]);max_motion_speed=max(max_motion_speed,float(np.max(abs(np.diff(tr[:,-2])/dt))))
            if r['service']:
                assert abs(r['rail_final']-(0 if c['new'] else 1.68))<.10
            a=r['declared'];truth=int(abs(r['rail_final'])<.1)
            if not r['service']:out='motor_failure'
            elif a<0:out='unknown'
            elif a!=truth:out='wrong'
            else:
                ok=any(q['kind']!='historical' and x==a and q['audit_pixels_clear_occupied'][a]>=20 and abs(q['rail_actual']-(0 if a else 1.68))<.1 for q,x in zip(r['reads'],s))
                out='supported' if ok else 'true_unsupported'
            published[name][out]+=1
        except Exception as err:failures.append(dict(layout=c['i'],world=c['world'],policy=name,error=str(err),type=type(err).__name__))
    equal=sum(len(set(v))==1 and len(v)==6 for v in pairs.values())
    for n in NAMES:
        c=primary['policy'][n]['counts']
        assert all(published[n][k]==c.get(k,0) for k in ('motor_failure','wrong','unknown','true_unsupported','supported','world_not_settled')) if not failures else True
    result=dict(checks=dict(count),complete_six_policy_identical_predispatch_camera_pairs=equal,geometry_worlds=len(pairs),failures=failures,
                platform_loaded_fraction_min_median_max=[min(support),float(np.median(support)),max(support)],
                max_measured_cargo_speed_m_s=max_motion_speed,reconstructed_report_categories={n:dict(c) for n,c in published.items()})
    (HERE/'audit.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
