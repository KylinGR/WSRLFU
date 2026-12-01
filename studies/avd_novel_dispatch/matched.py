"""Fixed coverage on the actual score-dependent tracking routes of each physical-view actor."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from run import CacheGallery, UnnamedBroker, GROUPS, next_move, OPEN, read, overlap


def acquire(actor,fit,path):
    actor=actor.resolve();fit=fit.resolve()
    def restrict(event,args):
        if event!='open' or not isinstance(args[0],str):return
        f=Path(args[0]).resolve()
        if f.suffix in ('.npy','.json') and f!=fit and not f.is_relative_to(actor):
            raise PermissionError(f'Denied before threshold trajectories seal: {f.name}')
    sys.addaudithook(restrict)
    try:(actor.parent/'score'/'evaluation.json').read_bytes()
    except PermissionError:pass
    else:raise AssertionError('Unsealed evaluation source')
    jobs=read(actor/'test_jobs.json')
    order=[t for g in GROUPS for t in jobs[g]]
    thresholds=read(fit)['registered_previous']
    gal=CacheGallery(actor)
    data={}
    for mode in ('full','detector','unnamed'):
        cfg=thresholds['detector' if mode=='detector' else 'fusion']
        if mode=='unnamed':pool=UnnamedBroker(read(actor/'unnamed_views.json'),gal)
        else:physical=read(actor/'test_actor.json')
        routes=[]
        for scene,n,obj,frame in order:
            seen=Counter();tape=[]
            for k in range(13):
                seen[frame]+=1
                if mode=='unnamed':
                    edges,box,score=pool.best(scene,frame,obj)
                else:
                    row=physical[scene][frame];edges=row['edges'];rec=row['proposals'].get(str(obj))
                    box=None;score=-np.inf
                    if rec:
                        d,coords,feature=rec;keys=gal.keys(obj)
                        if mode=='detector':
                            box=coords;score=d
                        elif keys and feature:
                            box=coords;score=.5*(d+max(gal.exact(feature,j) for j in keys))
                pref='forward'
                if box is not None and score>=cfg['track']:
                    cx=(box[0]+box[2])/2
                    pref='rotate_ccw' if cx<640 else ('rotate_cw' if cx>1280 else 'forward')
                tape.append([frame,box,None if box is None else score])
                if k==12 or not edges:break
                frame=next_move(edges,seen,pref)
                if frame==OPEN:break
            routes.append(tape)
        data[mode]=routes
    path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),sort_keys=True,allow_nan=False).encode(),mtime=0))


def crossing(routes,threshold):
    return [next((i for i,(_,_,s) in enumerate(r) if s is not None and s>=threshold),len(r)) for r in routes]


def threshold_rows(routes,lower):
    points=defaultdict(list)
    for j,r in enumerate(routes):
        for i,(_,_,s) in enumerate(r):
            if s is not None and s>lower:points[s].append((j,i))
    return sorted(points.items(),reverse=True)


def coverage_threshold(points,lengths,count,original=None):
    if original is not None:return [(1.,float(original))]
    current=list(lengths);signed=0;prev=(0,2.)
    for value,changes in points:
        for j,i in changes:
            if current[j]==lengths[j]:signed+=1
            current[j]=min(i,current[j])
        if signed==count:return [(1.,value)]
        if signed>count:
            weight=(count-prev[0])/(signed-prev[0])
            return [(1-weight,prev[1]),(weight,value)]
        prev=(signed,value)
    raise ValueError(f'Cannot reach fixed coverage {count} given {signed}')


def match(work,log,out):
    raw=json.loads(gzip.decompress(log.read_bytes()));jobs=read(work/'actor'/'test_jobs.json')
    sequence=[t for g in GROUPS for t in jobs[g]]
    fit=read(work/'calibration'/'frozen.json')['registered_previous']
    targets={'novel':{'f1':437,'p80':395},'familiar':{'f1':875,'p80':778}}
    seal={};requests={'novel':range(1930),'familiar':range(1930,4180)}
    # First choose every reporting threshold from scores and the previously declared counts.
    for group,ids in requests.items():
        for mode,all_routes in raw.items():
            cfg=fit['detector' if mode=='detector' else 'fusion']
            routes=[all_routes[j] for j in ids];lengths=[len(r) for r in routes]
            points=threshold_rows(routes,cfg['track'])
            for cut in ('f1','p80'):
                target=targets[group][cut]
                seal[group,mode,cut]=coverage_threshold(points,lengths,target,cfg[cut] if mode=='full' else None)
    truth=read(work/'score'/'evaluation.json')
    results=read(Path(__file__).parent/'results.json')['arms']
    matched={};frontiers={};checks=0
    for group,ids in requests.items():
        for mode,all_routes in raw.items():
            cfg=fit['detector' if mode=='detector' else 'fusion']
            pop=[all_routes[j] for j in ids];L=[len(r) for r in pop]
            hit=[]
            for tape,j in zip(pop,ids):
                scene,_,obj,_=sequence[j]
                hit.append([b is not None and any(int(z[4])==obj and overlap(b,z[:4])>.3 for z in truth[scene][im]) for im,b,s in tape]+[False])
            for cut in ('f1','p80'):
                tr=json.loads(gzip.decompress((work/'traces'/f'registered_previous-{cut}-{mode}-0.gz').read_bytes()))
                sel=crossing(pop,cfg[cut])
                for i,ticket in enumerate(ids):
                    events=tr[ticket]['events'];tape=pop[i];j=sel[i]
                    assert [e[0] for e in events]==[e[0] for e in tape[:j+1]]
                    if j==len(tape):assert events[-1][1]=='OPEN'
                    else:assert events[-1][1]=='REPORT' and events[-1][2]==tape[j][1]
                    checks+=1
                c=Counter()
                for weight,tau in seal[group,mode,cut]:
                    selected=crossing(pop,tau)
                    c['signed']+=weight*sum(a<b for a,b in zip(selected,L))
                    c['correct']+=weight*sum(hit[i][a] for i,a in enumerate(selected))
                    c['views']+=weight*sum(min(a+1,L[i]) for i,a in enumerate(selected))
                c['precision']=c['correct']/c['signed']
                matched[f'{group}/{cut}/{mode}']=dict(weights_and_thresholds=seal[group,mode,cut],**c)
            ref=results['registered_previous-f1-full-0'][group]
            numerator=ref['correct'];denominator=ref['signed']
            # Every score may change a first report even when the signed total remains fixed.
            points=threshold_rows(pop,cfg['track']);current=list(L);correct=0;signed=0;views=sum(L)
            best=None
            for tau,changes in points:
                for j,i in changes:
                    old=current[j]
                    if i>=old:continue
                    if old==L[j]:signed+=1
                    correct+=int(hit[j][i])-int(hit[j][old]);views+=min(i+1,L[j])-min(old+1,L[j]);current[j]=i
                if correct*denominator>=signed*numerator and signed:
                    candidate=(signed,correct,tau,views)
                    if best is None or candidate[:3]>best[:3]:best=candidate
            frontiers[group+'/'+mode]=dict(required_precision=numerator/denominator,maximum_signed=best[0] if best else 0,
                     correct=best[1] if best else 0,threshold=best[2] if best else None,views=best[3] if best else None)
    out.write_text(json.dumps(dict(matched=matched,hindsight_precision=frontiers,fully_reconstructed_original_traces=checks),
                              indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    a=sp.add_parser('seal');a.add_argument('actor',type=Path);a.add_argument('fit',type=Path);a.add_argument('out',type=Path)
    s=sp.add_parser('score');s.add_argument('work',type=Path);s.add_argument('tapes',type=Path);s.add_argument('out',type=Path)
    args=p.parse_args()
    if args.cmd=='seal':acquire(args.actor,args.fit,args.out)
    else:match(args.work,args.tapes,args.out)
