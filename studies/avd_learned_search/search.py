"""Seal acquired search actions before opening any evaluation-room reference annotations."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from optics import Gallery,read
from prepare import ACTIONS,GROUPS

OPEN='OPEN';STOP='REPORT'


class Broker:
    def __init__(self,work,b,mode):
        self.graph=read(work/'test_actor.json')
        self.gal=Gallery(work);self.b=b;self.mode=mode
        self.observed={}
    def purchase(self,room,frame,obj):
        if frame not in self.graph[room]:raise KeyError((room,frame))
        key=(room,frame,obj);row=self.graph[room][frame]
        proposal=row['proposals'].get(str(obj))
        self.observed[key]=proposal[2] if proposal else None
        return key,row['edges'],proposal
    def bounds(self,key,feature,keys):
        assert self.observed[key]==feature and self.mode in ('reopen','permanent')
        return self.gal.interval(feature,keys,self.b)
    def approx(self,key,feature,keys):
        assert self.observed[key]==feature and self.mode=='naive'
        return self.gal.approx(feature,keys,self.b)
    def keys(self,target):return self.gal.keys(target)
    def original(self,key,feature,card,granted):
        assert self.observed[key]==feature and card in granted and self.mode in ('full','reopen')
        return self.gal.exact(feature,card)


def next_move(edges,visits,preference):
    priorities=tuple(dict.fromkeys([preference,*ACTIONS]))
    opts=[(visits[edges[a]],rank,edges[a]) for rank,a in enumerate(priorities) if a in edges]
    return min(opts)[2] if opts else OPEN


def episode(broker,ticket,level,b,mode,retained):
    room,name,obj,frame=ticket
    keys=broker.keys(obj)
    visits=Counter();headers=set();grants=set();events=[]
    cold_proofs=0;uncertain=0;available=0
    for step in range(13):
        k,edges,proposal=broker.purchase(room,frame,obj);visits[frame]+=1
        explore=OPEN if step==12 else next_move(edges,visits,'forward')
        if proposal is None:
            outcome=explore
        else:
            score,box,feature=proposal;cx=.5*(box[0]+box[2])
            pref='rotate_ccw' if cx<640 else ('rotate_cw' if cx>1280 else 'forward')
            follow=OPEN if step==12 else next_move(edges,visits,pref)
            def action(x):
                return STOP if x>=level['sign'] else (follow if x>=level['track'] else explore)
            if mode=='detector':
                available+=1;outcome=action(score)
            elif not feature or not keys:
                outcome=explore
            elif mode=='full':
                available+=1;grants.update(keys)
                outcome=action(.5*(score+max(broker.original(k,feature,j,grants) for j in keys)))
            else:
                available+=1;headers.update(keys)
                if mode=='naive':
                    outcome=action(.5*(score+broker.approx(k,feature,keys).max()))
                else:
                    lo,hi,_=broker.bounds(k,feature,keys)
                    lo=lo.copy();hi=hi.copy()
                    for i,key in enumerate(keys):
                        if key in retained:
                            val=broker.original(k,feature,key,retained);lo[i]=hi[i]=val
                    while True:
                        low=.5*(score+lo.max());high=.5*(score+hi.max())
                        tests=[low,high]
                        if low<=level['track']<=high:tests.append(level['track'])
                        if low<=level['sign']<=high:tests.append(level['sign'])
                        outcomes={action(v) for v in tests}
                        if len(outcomes)==1:
                            outcome=outcomes.pop();cold_proofs+=1
                            break
                        if mode=='permanent':
                            outcome=explore;uncertain+=1;break
                        assert mode=='reopen'
                        candidates=[i for i,key in enumerate(keys) if key not in retained]
                        assert candidates
                        j=max(candidates,key=lambda i:(hi[i],-i));key=keys[j]
                        grants.add(key);retained.add(key)
                        val=broker.original(k,feature,key,retained);lo[j]=hi[j]=val
        events.append((frame,outcome,proposal[1] if outcome==STOP else None))
        if outcome in (OPEN,STOP):break
        frame=outcome
    assert len(events)<=13 and events[-1][1] in (OPEN,STOP)
    return dict(events=events,headers=sorted(headers),purchases=sorted(grants),available=available,ambiguous_fallback=uncertain,
                certified_actions=cold_proofs)


def run(work,fit,out):
    jobs=read(work/'test_jobs.json');cuts=read(fit);runs={}
    # Every policy is given a distinct acquisition interface. Cache cannot carry labels or scores across actions.
    for mode in ('full','detector','reopen','permanent','naive'):
        for b in ((2,4,8) if mode not in ('full','detector') else (0,)):
            broker=Broker(work,b,mode)
            for boundary in ('f1','p80'):
                cfg=cuts['detector' if mode=='detector' else 'fusion']
                level={'sign':cfg[boundary] if cfg[boundary] is not None else np.inf,'track':cfg['track']}
                for caching in (('cold','shared') if mode=='reopen' else ('cold',)):
                    shared=set();ordered=[]
                    for group in GROUPS:
                        for ticket in jobs[group]:
                            broker.observed.clear()
                            row=episode(broker,ticket,level,b,mode,shared if caching=='shared' else set())
                            assert set(f for _,f,_ in broker.observed)==set(r[0] for r in row['events'])
                            ordered.append(row)
                    key=f'{boundary}/{b}/{mode}/{caching}'
                    runs[key]=ordered
                    print(key,len(ordered),flush=True)
    stream=json.dumps(runs,sort_keys=True,separators=(',',':')).encode()
    out.write_bytes(gzip.compress(stream,mtime=0));print('frozen',hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','fit','trace'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.work,a.fit,a.trace)
