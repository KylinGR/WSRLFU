"""Check semantic decisions, held views, matched observations and layout-paired times from native records."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects

HERE=Path(__file__).resolve().parent

def extract(rgb,limits):
    red,green,blue=rgb.astype('int16').transpose((2,0,1))
    marker=(red-green>35)&(blue-green>25)&(red>60)&(blue>45)
    height,width=marker.shape
    marker[:int(.15*height)]=False;marker[int(.93*height):]=False
    blobs,n=label(marker);size=np.bincount(blobs.ravel());boxes=[]
    for i,r in enumerate(find_objects(blobs),1):
        if r is not None and size[i]>=2:boxes.append(r)
    if len(boxes)<2:f=[0,0,len(boxes),0]
    else:
        l=min(s[1].start for s in boxes);r=max(s[1].stop for s in boxes);span=r-l
        top=max(0,int(min(s[0].start for s in boxes)-.7*span));bot=min(height,int(max(s[0].stop for s in boxes)+.3*span)+1)
        a=(red-green>17)&(green-blue>13)&(red>60)
        b=(blue-red>26)&(blue-green>16)&(blue>53)
        f=[int(a[top:bot,l:r].sum()),int(b[top:bot,l:r].sum()),len(boxes),span] if span>=7 else [0,0,len(boxes),span]
    o,b,m,w=f
    if m<limits[3] or w<7:return f,-1
    if o>=max(5,w*w*limits[0]):return f,1
    return f,0 if b>=max(5,w*w*limits[1]) and o<max(3,w*w*limits[2]) else -1

def truth(sides,target):
    possible={int(target in (x,y)) for x,y in product((0,1),repeat=2) if all(a<0 or a==b for a,b in zip(sides,(x,y)))}
    return possible.pop() if len(possible)==1 else -1

def read(folder,limits,base):
    r=json.loads((folder/'mission.json').read_bytes());t=r['target'];old=r['config']['old'];now=r['config']['new']
    labels=[];images=[];states=[];verified=[]
    for k,o in enumerate(r['reads']):
        assert o['kind']==('historical','balcony','dock_return')[k] and o['turned']
        with Image.open(folder/(o['kind']+'.png')) as src:rgb=np.array(src.convert('RGB'))
        assert rgb.shape==(192,256,3)
        h=sha256(rgb.tobytes()).hexdigest();assert h==o['sha']
        vect,s=extract(rgb,limits);assert vect==o['feat']
        # Source-overlap counts were obtained by a separate native mesh render in original integration.
        assert all(0<=v<=min(a,b) for v,a,b in zip(o['source_votes'],o['audit_pixels_clear_occupied'],[vect[1],vect[0]]))
        state=int(abs(o['rail_actual'])<.1);expected=0. if state==1 else 1.68
        assert abs(o['rail_actual']-expected)<.1 and state==(old if k==0 else now)
        verified.append(state if s==state and o['source_votes'][state]>=20 else -1);states.append(state)
        labels.append(s);images.append((h,o['time'],tuple(o['base'])))
    stable=r['current_stability_20ms'];assert stable[2]>0 and all(abs(v-(0. if now else 1.68))<.1 for v in stable[:2])
    early=truth(labels[:2],t);must_return=labels[1]<0 and (True if not base else early<0)
    assert must_return==r['returned'] and len(labels)==2+int(must_return)
    update={v for v in labels[1:] if v>=0};final=[labels[0],update.pop() if len(update)==1 else -1]
    assert final==r['final_memory'];declared=truth(final,t);assert declared==r['declared']
    if declared>=0:assert declared==int(t in states[:2])
    verified_fields=[verified[0],next((v for v in verified[1:] if v>=0),-1)]
    supported=declared>=0 and truth(verified_fields,t)==declared
    assert r['service']
    ee={v['event']:v for v in r['events']}
    assert ee['onboard_decision']['ok']==must_return
    assert ('descend_transport_start' in ee)==must_return
    assert ('RGB_dock_return' in ee)==must_return
    assert abs(r['elapsed']-ee['finish']['time'])<1.e-8
    nr=0
    if base:
        with np.load(folder/'trace.npz',allow_pickle=False) as temp:
            tape=temp['trajectory'];nr=len(tape)
            assert np.all(np.diff(tape[:,0])>0) and tape.shape[1]==24
            assert np.max(tape[:,3])-np.min(tape[:,3])>2.
    else:
        assert r['verified_outcome']==('supported' if supported else 'unknown')
    return dict(pics=tuple(images[:2]),normalized=(r['config']['i'],r['config']['seed'],r['config']['shelf_x'],r['config']['height'],
                 r['config']['light'],r['config']['mu'],r['config']['offset'],r['config']['yaw'],r['config']['stratum']),
                signs=tuple(labels[:2]),feats=tuple(tuple(v['feat']) for v in r['reads'][:2]),
                time=r['elapsed'],supported=int(supported),declared=declared,returned=int(must_return),views=len(labels),
                state=tuple(states[:2]),track_rows=nr,open_then_supported=int(supported and final[1]<0),
                signed=tuple(labels),final=tuple(final))

def bootstrap(deltas):
    vals=np.array([np.mean(v) for _,v in sorted(deltas.items())]);rng=np.random.default_rng(20261201)
    sample=rng.choice(vals,size=(20000,len(vals)),replace=True).mean(axis=1)
    return dict(layouts=len(vals),saving_mean_s=float(vals.mean()),percentile_95_s=np.quantile(sample,[.025,.975]).tolist())

def run(a):
    limits=json.loads((HERE.parent/'onboard_visual_patrol_pilot/fit.json').read_bytes())['threshold']
    declared=json.loads((HERE/'current_first_results.json').read_bytes());groups=defaultdict(Counter)
    registry=json.loads((HERE/'results.json').read_bytes())
    normalized={(r['mode'],r['layout'],r['old']):r for r in registry['pairs']}
    current_index={(r['layout'],r['world'],r['target']):r for r in declared['missions']}
    totals=Counter();modes={};delta=defaultdict(lambda:defaultdict(list))
    for cond in ('normal','texture','mount','dim'):
        jobs=[p for p in (a.original/cond).rglob('mission.json')]
        assert len(jobs)==192
        cnt=Counter();sites=set()
        for layout in range(24):
            saved={}
            for initial,current,tar in product((0,1),repeat=3):
                world=initial*2+current;subpath=Path(f'{layout:03d}')/f'w{world}'/f't{tar}'
                base=read(a.original/cond/subpath,limits,True);saved[initial,current,tar]=base
                assert base['state']==(initial,current)
                totals.update(archived_missions=1,archive_png=base['views'],archived_motion_samples=base['track_rows'])
                cnt.update(assigned=1,supported=base['supported'],unresolved=int(base['declared']<0),returns=base['returned'],reads=base['views'])
            assert len({v['normalized'] for v in saved.values()})==1
            for h in (0,1):
                row=normalized[cond,f'{layout:03d}',h]
                four=[saved[h,c,t] for c,t in product((0,1),repeat=2)]
                # Across opposite physical berth states AND across both query labels.
                pixel=len({tuple(x[0] for x in j['pics']) for j in four})==1
                strict=len({j['pics'] for j in four})==1
                features=len({j['feats'] for j in four})==1
                inferred=row['across_orders_pixels'] and all(z['pixel_time_pose'] for z in row['same_by_work_order'].values())
                assert strict==inferred
                cnt.update(physical_pairs=1,all_four_rgb_equal=pixel,all_four_rgb_time_pose_equal=strict,all_four_features_equal=features)
                if strict:sites.add(layout)
                stable=[int(h in (h,c)) for c in (0,1)];sensitive=[int(1-h in (h,c)) for c in (0,1)]
                assert stable==[1,1] and sensitive[0]!=sensitive[1]
                if strict:
                    for c,t in product((0,1),repeat=2):
                        x=saved[h,c,t]
                        k='stable' if t==h else 'sensitive'
                        cnt[k+'_n']+=1;cnt[k+'_returns']+=x['returned'];cnt[k+'_supported']+=x['supported']
                        cnt[k+'_unresolved']+=int(x['declared']<0);cnt[k+'_current_open_supported']+=x['open_then_supported']
                if cond!='normal':continue
                for c,t in product((0,1),repeat=2):
                    w=h*2+c;path=Path(f'{layout:03d}')/f'w{w}'/f't{t}'
                    x=saved[h,c,t];y=read(a.current/path,limits,False)
                    assert x['normalized']==y['normalized'] and x['pics']==y['pics'] and x['state']==y['state']
                    assert x['signed'][:2]==y['signed'][:2]
                    totals.update(new_missions=1,new_png=y['views'],same_policy_rgb_time_pose_prefix=1)
                    published=current_index[layout,w,t];assert strict==published['alias']
                    for evaluated,r in zip(published['policy_pair'],(x,y)):
                        assert evaluated['supported']==r['supported'] and evaluated['returns']==r['returned'] and abs(evaluated['seconds']-r['time'])<1e-8
                    cuts=['all']+(['alias','alias/'+('stable' if t==h else 'sensitive')] if strict else [])
                    for filter in cuts:
                        delta[filter][layout].append(y['time']-x['time'])
                        for mode,j in [('query',x),('current',y)]:
                            g=groups[filter+'/'+mode]
                            g.update(n=1,reads=j['views'],seconds=j['time'],returns=j['returned'],supported=j['supported'],unresolved=int(j['declared']<0),exact_policy_prefix=1)
        cnt['distinct_strict_layouts']=len(sites);modes[cond]=cnt
    for k,row in declared['groups'].items():
        for key,v in row.items():assert abs(v-groups[k][key])<1.e-7
    return dict(source_observations=totals,assignment_totals=modes,comparison=groups,
                descriptive_paired_layout_bootstrap={k:bootstrap(v) for k,v in delta.items()})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for p in ('original','current','out'):ap.add_argument(p,type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(run(a),sort_keys=True,indent=2)+'\n')
