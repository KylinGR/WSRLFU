"""Seal original-grid policies, denied-channel controls and learned refinements on author-held-out targets."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'avd_learned_search'))
from optics import Gallery, overlap, cutoff, read
from search import Broker, episode, next_move, OPEN, STOP

GROUPS=tuple(f'{task}_{obj}_objects_familiar_scenes' for obj in ('unfamiliar','familiar') for task in ('exploration','approaching'))


def home(s):
    return s.rsplit('_',1)[0]


class CacheGallery(Gallery):
    @lru_cache(maxsize=300000)
    def exact(self,current,key):
        return super().exact(current,key)


def fit(actor,cal,out):
    gal=CacheGallery(actor);bins={'fusion':[],'detector':[]};visible=0
    for scene,obj,im,rec,truth in read(cal/'training.json'):
        present=any(int(x[4])==obj for x in truth)
        visible+=present
        if rec is None:continue
        score,box,feature=rec
        good=any(int(x[4])==obj and overlap(box,x[:4])>.3 for x in truth)
        bins['detector'].append((score,good))
        keys=[k for s,k in gal.groups.get(str(obj),[]) if home(s)!=home(scene)]
        if not feature or not keys:continue
        val=max(gal.exact(feature,k) for k in keys)
        bins['fusion'].append((.5*(score+val),good))
    strict={a:cutoff(v,visible) for a,v in bins.items()}
    fitted={'registered_previous':read(cal/'original.json'),'strict_home':strict}
    out.write_text(json.dumps(fitted,indent=2,sort_keys=True)+'\n')


class NamedBroker(Broker):
    def __init__(self,graph,gal,b,mode):
        self.graph=graph
        self.gal=gal
        self.b=b
        self.mode=mode
        self.observed={}

    def keys(self,target):
        return () if self.mode=='no_enrollment' else self.gal.keys(target)


class UnnamedBroker:
    def __init__(self,views,gal):
        self.views=views;self.gal=gal

    @lru_cache(maxsize=50000)
    def best(self,scene,frame,obj):
        keys=self.gal.keys(obj)
        row=self.views[scene][frame]
        best=None;score=-float('inf')
        for detector,box,feature in row['proposals'] if keys else ():
            value=.5*(detector+max(self.gal.exact(feature,k) for k in keys))
            if value>score:
                best=box;score=value
        return row['edges'],best,score

    def route(self,ticket,level):
        room,name,obj,frame=ticket;visits=Counter();grants=set();events=[];available=0
        for step in range(13):
            visits[frame]+=1
            edges,box,value=self.best(room,frame,obj)
            if box is not None:
                available+=1;grants.update(self.gal.keys(obj))
            if box is not None and value>=level['sign']:
                outcome=STOP
            elif step==12:
                outcome=OPEN
            else:
                pref='forward'
                if box is not None and value>=level['track']:
                    center=(box[0]+box[2])/2
                    pref='rotate_ccw' if center<640 else ('rotate_cw' if center>1280 else 'forward')
                outcome=next_move(edges,visits,pref)
            events.append((frame,outcome,box if outcome==STOP else None))
            if outcome in (OPEN,STOP):break
            frame=outcome
        return dict(events=events,headers=[],purchases=sorted(grants),available=available,ambiguous_fallback=0,certified_actions=0)


def acquire(actor,trained,dest,interface):
    actor=actor.resolve()
    trained=trained.resolve()
    def restrict(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        if path.suffix not in ('.npy','.json'):return
        if path==trained:return
        if not path.is_relative_to(actor):raise PermissionError(f'Actor attempted to read unavailable data {path.name}')
        forbidden='test_actor.json' if interface=='unnamed' else 'unnamed_views.json'
        if path.name==forbidden:raise PermissionError(f'Actor attempted the other detector interface: {path.name}')
    sys.addaudithook(restrict)
    for unavailable in (actor.parent/'score'/'evaluation.json',actor/('test_actor.json' if interface=='unnamed' else 'unnamed_views.json')):
        try:unavailable.read_text()
        except PermissionError:pass
        else:raise AssertionError('Decision-side data permission did not deny a forbidden file')
    jobs=read(actor/'test_jobs.json')
    tickets=[row for g in GROUPS for row in jobs[g]]
    assert len(tickets)==4180
    fitted=read(trained)
    gallery=CacheGallery(actor)
    if interface=='named':
        graph=read(actor/'test_actor.json')
        conditions=[('full',0),('detector',0),('no_enrollment',0)]+[(mode,b) for b in (4,8) for mode in ('reopen','permanent','naive')]
    else:
        conditions=[('unnamed',0)]
        anonym=UnnamedBroker(read(actor/'unnamed_views.json'),gallery)
    for mode,b in conditions:
        if interface=='named':broker=NamedBroker(graph,gallery,b,mode)
        for fitname,model in fitted.items():
            for goal in ('f1','p80'):
                cfg=model['detector' if mode=='detector' else 'fusion']
                level={'sign':cfg[goal] if cfg[goal] is not None else np.inf,'track':cfg['track']}
                name=f'{fitname}-{goal}-{mode}-{b}'
                output=dest/(name+'.gz')
                traces=[]
                for ticket in tickets:
                    if interface=='named':
                        broker.observed.clear()
                        result=episode(broker,ticket,level,b,mode,set())
                        assert {k[1] for k in broker.observed}=={e[0] for e in result['events']}
                    else:result=anonym.route(ticket,level)
                    traces.append(result)
                stream=json.dumps(traces,sort_keys=True,separators=(',',':')).encode()
                payload=gzip.compress(stream,compresslevel=5,mtime=0)
                output.write_bytes(payload)
                print(name,hashlib.sha256(payload).hexdigest(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='mode',required=True)
    f=subs.add_parser('fit');f.add_argument('actor',type=Path);f.add_argument('cal',type=Path);f.add_argument('out',type=Path)
    a=subs.add_parser('acquire');a.add_argument('actor',type=Path);a.add_argument('fit',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--interface',choices=('named','unnamed'),required=True)
    args=p.parse_args()
    if args.mode=='fit':fit(args.actor,args.cal,args.out)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        acquire(args.actor,args.fit,args.out,args.interface)
