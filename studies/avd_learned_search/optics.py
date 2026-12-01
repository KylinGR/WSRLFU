"""Learned proposal features, source-matched costs and signed bound evaluator."""
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import numpy as np

SIB=Path(__file__).resolve().parent.parent/'hsr_learned_partial'/'codec.py'
spec=importlib.util.spec_from_file_location('inception_block_certificate',SIB)
codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
codec.DIM=2048;codec.STEP=256;codec.DOT_GAMMA=codec.DIM*codec.U32/(1-codec.DIM*codec.U32)


def read(p):return json.loads(p.read_bytes())
def normalize(value):
    assert value.dtype==np.float32 and value.shape==(2048,) and np.isfinite(value).all()
    n=np.linalg.norm(value.astype(float))
    if n==0:raise ValueError('None of the registered current or historical features may be an invalid zero vector')
    return np.asarray(value.astype(float)/n,dtype=np.float32)


class Vectors:
    def __init__(self,work):
        self.work=work
    @lru_cache(maxsize=64000)
    def get(self,key):
        return normalize(np.load(self.work/'features'/key,allow_pickle=False))


class Gallery:
    def __init__(self,work):
        self.vectors=Vectors(work);self.groups=read(work/'gallery.json')
    def keys(self,target,exclude=None):
        return tuple(k for s,k in self.groups.get(str(target),[]) if s!=exclude)
    def exact(self,current,key):
        return float(np.clip(np.dot(self.vectors.get(current),self.vectors.get(key)),-1,1))
    @lru_cache(maxsize=2000)
    def header(self,key,b):
        return codec.encode(self.vectors.get(key),b)
    @lru_cache(maxsize=2000)
    def price(self,key,b,mode):
        payload=self.vectors.get(key).astype('<f4',copy=False).tobytes() if mode=='full' else self.header(key,b)[mode=='naive']
        return len(codec.wire(payload))
    @lru_cache(maxsize=64000)
    def approx(self,current,keys,b):
        x=self.vectors.get(current)
        centers=np.stack([codec.parse(self.header(k,b)[1],b)[0].ravel() for k in keys])
        return np.clip(centers@x.astype(float),-1,1)

    @lru_cache(maxsize=64000)
    def interval(self,current,keys,b):
        x=self.vectors.get(current)[None,:]
        low,high,approx=codec.support(x,[self.header(k,b)[0] for k in keys],b)
        # Invert the monotone sqrt(1−cosine) distance returned by the shared HSR codec.
        return np.maximum(-1,1-high[0]**2-1e-7),np.minimum(1,1-low[0]**2+1e-7),np.clip(1-approx[0]**2,-1,1)


def overlap(box,b):
    d=max(0,min(box[2],b[2])-max(box[0],b[0]))*max(0,min(box[3],b[3])-max(box[1],b[1]))
    u=(box[2]-box[0])*(box[3]-box[1])+(b[2]-b[0])*(b[3]-b[1])-d
    return d/u if u>0 else 0


def cutoff(values,present):
    bins={}
    for value,correct in values:
        n,t=bins.get(value,(0,0));bins[value]=(n+1,t+int(correct))
    best=(-1.,None);strict=None;n=t=0
    for score,(n1,t1) in sorted(bins.items(),reverse=True):
        n+=n1;t+=t1
        f1=2*t/(present+n)
        if f1>best[0]:best=(f1,score)
        if n>=10 and t/n>=.8:strict=score
    return dict(f1=best[1],p80=strict,track=float(np.median([s for s,y in values])),n_scored=len(values),
                true_target_visible=present,maximum_calibration_f1=best[0])


def fit(work,output):
    gallery=Gallery(work);records=read(work/'training.json')
    values={'fusion':[],'detector':[]};visible=0
    for s,obj,frame,rec,truth in records:
        present=any(int(z[4])==obj for z in truth);visible+=present
        if rec is None:continue
        score,box,feature=rec
        correct=any(int(z[4])==obj and overlap(box,z[:4])>.3 for z in truth)
        values['detector'].append((score,correct))
        keys=gallery.keys(obj,s)
        if not keys or not feature:continue
        similarity=max(gallery.exact(feature,k) for k in keys)
        values['fusion'].append((.5*(score+similarity),correct))
    result={m:cutoff(rows,visible) for m,rows in values.items()}
    result['calibration_scene_target_views']=len(records)
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();fit(a.work,a.output)
