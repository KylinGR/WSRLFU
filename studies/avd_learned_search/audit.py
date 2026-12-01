"""Independently check issued routes, source rectangles, and replay physically withheld gallery records."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import numpy as np

from optics import Gallery,codec,read
from prepare import GROUPS
from search import Broker,OPEN,STOP,episode


class RestrictedGallery:
    def __init__(self,path,registry):
        self.path=path;self.registry=registry
    def keys(self,target):
        return tuple(self.registry[str(target)])
    @staticmethod
    def id(key):return sha256(key.encode()).hexdigest()
    @lru_cache(maxsize=4096)
    def load(self,source,key):
        return np.load(self.path/source/(self.id(key)+'.npy'),allow_pickle=False)
    @lru_cache(maxsize=1024)
    def header(self,k):
        return (self.path/'headers'/self.id(k)).read_bytes()
    @lru_cache(maxsize=64000)
    def interval(self,feat,keys,b):
        lo,hi,est=codec.support(self.load('acquired',feat)[None,:],[self.header(k) for k in keys],b)
        return np.maximum(-1,1-hi[0]**2-1e-7),np.minimum(1,1-lo[0]**2+1e-7),np.clip(1-est[0]**2,-1,1)
    def exact(self,feat,key):
        x=self.load('acquired',feat);v=self.load('granted',key)
        return float(min(1,max(-1,np.dot(x,v))))


def intersection(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if min(w,h)<=0:return 0.
    return w*h / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)


def examine(work,source,trace,results):
    plans=json.loads(gzip.decompress(trace.read_bytes()));expected=read(results)
    assert sha256(trace.read_bytes()).hexdigest()==expected['sealed_actions_sha256']
    groups=read(work/'test_jobs.json');jobs=[t for grp in GROUPS for t in groups[grp]]
    raw={s:read(source/'source_members'/(s+'.json')) for s in {j[0] for j in jobs}}
    count=Counter();targetnames=Counter(str(obj) for _,_,obj,_ in jobs)
    for key,rows in plans.items():
        visited=signed=correct=0
        for i,((s,n,obj,start),rec) in enumerate(zip(jobs,rows)):
            events=rec['events']; assert events[0][0]==start
            visited+=len(events)
            for idx,(frame,out,box) in enumerate(events):
                node=raw[s][frame]
                if out==STOP:
                    assert idx==len(events)-1
                    stored=node['faster_rcnn_proposals']
                    assert box==[stored[k][obj-1] for k in (4,5,6,7)]
                    signed+=1
                    correct+=any(m[4]==obj and intersection(box,m)>.3 for m in node['bounding_boxes'])
                elif out==OPEN:assert idx==len(events)-1 and box is None
                else:
                    assert box is None and out==events[idx+1][0]
                    assert out in [node[d] for d in ('rotate_cw','rotate_ccw','forward','backward')]
        c=expected['arms'][key]['cohorts']['all']
        assert (c['view_purchases'],c['correct'],c['signed'])==(visited,correct,signed)
        count['raw_camera_action_checks']+=visited;count['finished_episode_checks']+=len(rows)
    g=Gallery(work);cut=read(work/'fit.json')['fusion'];actorgraph=read(work/'test_actor.json')
    hard={}
    for op in ('f1','p80'):
        for mode in ('reopen','permanent'):
            for caching in (('cold','shared') if mode=='reopen' else ('cold',)):
                b=8;ver=f'{op}/{b}/{mode}/{caching}';rows=plans[ver]
                admitted={k for r in rows for k in r['purchases']}
                registered={k for r in rows for k in r['headers']}
                acquired=set()
                for (s,n,obj,start),r in zip(jobs,rows):
                    for f,_,_ in r['events']:
                        p=actorgraph[s][f]['proposals'].get(str(obj))
                        if p and p[2]:acquired.add(p[2])
                reg={str(obj):g.keys(obj) for _,_,obj,_ in jobs}
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)
                    for sub in ('acquired','granted','headers'):(path/sub).mkdir()
                    session=RestrictedGallery(path,reg)
                    for k in registered:(path/'headers'/session.id(k)).write_bytes(g.header(k,b)[0])
                    for sub,ids in [('acquired',acquired),('granted',admitted)]:
                        for k in ids:np.save(path/sub/(session.id(k)+'.npy'),g.vectors.get(k),allow_pickle=False)
                    assert all(not (path/'granted'/(session.id(k)+'.npy')).exists() for k in registered-admitted)
                    assert not (path/'test_evaluation.json').exists()
                    server=object.__new__(Broker);server.graph=actorgraph;server.gal=session
                    server.b=b;server.mode=mode;server.observed={}
                    shared=set()
                    for job,original in zip(jobs,rows):
                        server.observed.clear()
                        out=episode(server,job,{'sign':cut[op],'track':cut['track']},b,mode,shared if caching=='shared' else set())
                        assert json.loads(json.dumps(out))==original
                    key=next(iter(registered-admitted))
                    try:session.load('granted',key)
                    except FileNotFoundError:pass
                    else:raise AssertionError('undeclared historical original remained readable')
                hard[ver]=dict(identical_episodes=len(rows),purchased_current_features_available=len(acquired),
                    eligible_historical_features=len(registered),originals_withheld=len(registered-admitted),permitted_originals=len(admitted))
    return dict(raw_native_checks=count,distinct_native_inputs=len(jobs),test_object_id_counts=targetnames,
      physical_feature_denial_runs=hard,source_metadata_sha256=sha256((work/'source.json').read_bytes()).hexdigest(),
      results_sha256=sha256(results.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('work','source','trace','results','output'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(examine(a.work,a.source,a.trace,a.results),indent=2,sort_keys=True)+'\n')
