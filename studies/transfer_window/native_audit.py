"""Independent source, control-interface, rail, and sealed-view geometry checks on the retained integrations."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json
from itertools import product
import numpy as np
from PIL import Image
from scipy.ndimage import label
HERE=Path(__file__).resolve().parent
def measure(im):
    v=im.astype(np.int16);red,green,blue=np.moveaxis(v,-1,0);h,w=red.shape
    f=(red-green>35)&(blue-green>25)&(red>60)&(blue>45);f[:int(.15*h)]=0;f[int(.93*h):]=0
    groups,n=label(f);sizes=np.bincount(groups.ravel());valid=np.flatnonzero(sizes[1:]>=2)+1;m=len(valid)
    if m<2:return [0,0,m,0,0]
    y,x=np.where(np.isin(groups,valid));left,right=x.min(),x.max()+1;span=right-left
    if span<7:return [0,0,m,int(span),0]
    yy,xx=np.indices(f.shape);roi=(xx>=left)&(xx<right)&(yy>=max(0,int(y.min()-.7*span)))&(yy<min(h,int(y.max()+1+.30*span)+1))
    masks=[(red-green>24)&(green-blue>13)&(red>59),(green-red>25)&(green-blue>17)&(green>49),(blue-red>26)&(blue-green>16)&(blue>53)]
    z=[int(np.sum(roi&mask)) for mask in masks];return [z[0],z[1],m,int(span),z[2]]
def outcome(r):
    if not r['completed']:return 'motor_failure'
    if r['prediction']<0:return 'unknown'
    c=r['assignment'];answer=r['prediction'];obs=next(q for q in r['receipts'] if q['kind']=='window')
    if answer!=c['cargo']:return 'wrong'
    if abs(obs['rail'])>=.1 or obs['source_pixels'][answer]<20:return 'true_unsupported'
    return 'supported'
def main():
    sums=Counter();fail=[];cache={};pairs=defaultdict(dict);labels=defaultdict(Counter);counts=Counter()
    low=[];hi=[];reject=[];amplitude=[];native=0
    for p in sorted((HERE/'test_raw').glob('*/*/*/episode.json')):
        r=json.loads(p.read_bytes());c=r['assignment'];key=(c['layout'],c['lead'],r['policy']);b=c['cargo']
        try:
            for q in r['receipts']:
                if not q['turned']:
                    assert not q['raw_sha'];continue
                pixels=np.array(Image.open(p.parent/(q['kind']+'.png')))
                s=hashlib.sha256(pixels.tobytes()).hexdigest();assert s==q['raw_sha'],'stored RGB digest'
                if s not in cache:cache[s]=measure(pixels)
                assert cache[s]==q['f'],'RGB features'
                sums['raw_images']+=1
                if q['kind'] in ('initial','preview'):
                    sums['previews_and_departures']+=1;sums['previews_and_departures_with_cargo_mesh']+=int(sum(q['source_pixels'][:2])>0)
                if q['kind'] in ('late_upper','window') and r['action']=='late':
                    pos=q['camera_xyz'];near=q['kind']=='window';xyz=[pos[0]+1.08,*pos[1:]] # x relative to A
                    (low if near else hi).append(xyz);xf,y,z=xyz
                    if near:good=-.6<=xf<=.75 and y<=.8 and 0<=z<=1.20
                    else:good=xf>=.74 and y<2.975 and z>=0
                    good &= abs(q['rail']-1.68)<.1
                    if not good:reject.append([*key,b,q['kind'],xyz,q['rail']])
            if len(r['receipts'])>1 and r['receipts'][1]['turned']:
                f=r['receipts'][1]['f'];nn,ww,bb=f[2:]
                v=nn>=2 and ww>=7 and bb>=max(7,.022*ww*ww)
                if r['policy']=='certificate':
                    want='wait' if v else 'descend' if c['lead']>=23.3 else 'pass';assert want==r['action'],'onboard decision'
            tr=np.load(p.parent/'motion.npz',allow_pickle=False)['track'];assert tr.shape[1]==24 and np.all(np.isfinite(tr)) and np.all(np.diff(tr[:,0])>0),'native track'
            sums['motion_samples']+=len(tr);st=[a for a in r['events'] if a['event'].endswith('transport_start')];en=[a for a in r['events'] if a['event'].endswith('transport_end')]
            for start,end in zip(st,en):
                moving=tr[(tr[:,0]>start['time'])&(tr[:,0]<end['time'])&(abs(tr[:,16])>.2)];assert len(moving)
                sums['completed_lift_legs']+=1;sums['moving_lift_samples']+=len(moving);sums['moving_lift_samples_without_foot']+=int(np.sum(moving[:,19]<1))
            if r['completed']:assert len(st)==len(en)==(3 if r['action'] in ('descend','late') else 1)
            if r['action']=='late' and r['completed']:
                time=r['decision']+c['lead']+11.
                z=tr[tr[:,0]>=time+.12,-2];amplitude.append(float(np.max(abs(z-1.68))))
            obs=[(q['kind'],q['raw_sha'],q['f'],q['turned']) for q in r['receipts']]
            pairs[key][b]=(obs,hashlib.sha256(tr.tobytes()).hexdigest(),r['action'],r['completed'])
            labels[r['policy']][outcome(r)]+=1
        except Exception as exc:fail.append([str(p.relative_to(HERE)),type(exc).__name__,str(exc)])
    for key,rows in pairs.items():
        a,b=rows[0],rows[1];sums['paired_physical_missions']+=1
        counts['same_selected_action_all_policies']+=int(a[2]==b[2]);counts['identical_kinematics_full']+=int(a[1]==b[1])
        if all(x[3] for x in (a,b)) and all(len(x[0])>=2 and all(q[-1] for q in x[0][:2]) for x in (a,b)):
            counts['full_two_exposure_paired_initial_histories']+=1
            counts['exact_two_early_images']+=int(all(l[1]==r[1] for l,r in zip(a[0][:2],b[0][:2])))
            counts['same_two_early_feature_vectors']+=int(all(l[2]==r[2] for l,r in zip(a[0][:2],b[0][:2])))
    ref=json.loads((HERE/'results.json').read_text())
    for k,c in labels.items():
        for cat in ('supported','unknown','wrong','true_unsupported','motor_failure'):
            assert c.get(cat,0)==ref['policies'][k]['totals'].get(cat,0)
    lim=(3.73-2.975)/(3.73-.8);minimum_x=1.31*(1-lim)-.6*lim
    result=dict(checked=dict(sums),paired_source_and_motion=dict(counts),distinct_pixel_arrays=len(cache),reported={k:dict(v) for k,v in labels.items()},errors=fail,
        visibility_bound=dict(lower_minimum_frontplane_intersection_x_rel=minimum_x,left_edge=.74,lower_z_at_front_max=.5*(1-lim)+1.2*lim,front_wall_height=.94,
        lower_camera_min=np.min(low,axis=0).tolist(),lower_camera_max=np.max(low,axis=0).tolist(),upper_camera_min=np.min(hi,axis=0).tolist(),upper_camera_max=np.max(hi,axis=0).tolist(),rejected=reject,maximum_sampled_retracted_rail_error_m=max(amplitude)))
    (HERE/'audit.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    if fail or reject:raise RuntimeError('audit exceptions retained')
if __name__=='__main__':main()
