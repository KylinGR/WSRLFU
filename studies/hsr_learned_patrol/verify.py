"""Rebuild the full decision separately and deny every unused exact learned record."""
import argparse,gzip,hashlib,json,sys,tempfile
from pathlib import Path
from collections import Counter
import numpy as np
from reader import Context,PatrolReader,DynamicArchive
from replay_learned import NativeBroker,population,instance,public_decision,start
from experiment import Actor

class Files(DynamicArchive):
    def __init__(self,bits,directory,allowed):
        super().__init__('reopen',bits);self.root=directory;self.allowed=allowed;self.wrote=set();self.read=set()
    def file(self,k):return self.root/(hashlib.sha256(k.encode()).hexdigest()+'.npy')
    def register(self,k,x):
        if k in self.full_size:return
        super().register(k,x);del self.raw[k]
        if k in self.allowed:np.save(self.file(k),x);self.wrote.add(k)
        else:assert not self.file(k).exists()
    def exact(self,k,permitted):
        if not permitted or k not in self.allowed:raise PermissionError(k)
        self.read.add(k);return np.load(self.file(k),allow_pickle=False)

class Independent:
    def __init__(self,ctx,wrapped):
        self.ctx=ctx;self.held={};self.wrapped=wrapped;self.c=Counter()
    def register(self,k,card,x):
        self.held[k]=x.copy()
        return self.wrapped.register(k,card,x)
    def pick(self,cache,room,date,card,cut):
        result=self.wrapped.pick(cache,room,date,card,cut)
        planes=[p for p in sorted(cache) if len(cache[p]['center'])]
        if cut is None or not planes:
            assert result is None;return result
        deep=np.concatenate([self.ctx.current(room,date,p,cache[p]) for p in planes])
        hist=np.concatenate([cache[p]['hist'] for p in planes])
        shape=np.concatenate([cache[p]['shape'] for p in planes])
        centers=np.concatenate([cache[p]['center'] for p in planes])
        native=lambda v:np.sqrt(np.maximum(0,1-np.clip(v,-1,1)))
        dg=native(deep@self.ctx.enrollment.T);do=native(deep@self.held[card['learned_source']])
        def merge(table,old,mask):
            lower=lambda val,t:np.min(val[:,t],axis=1) if np.any(t) else np.full(len(val),np.inf)
            plus=np.minimum(old,lower(table,mask));minus=lower(table,~mask)
            return plus+.30*np.maximum(0,.15-(minus-plus))
        fused=merge(dg,do,self.ctx.labels==card['name'])
        manual=[*self.ctx.classic.gallery,card]
        colors=np.stack([c['h'] for c in manual]);shapes=np.stack([c['s'] for c in manual])
        distances=.65*np.sqrt(np.maximum(0,1-np.clip(hist@colors.T,0,1)))+.35*np.minimum(np.abs(np.log((shape[:,None,:]+.02)/(shapes[None,:,:]+.02)))/np.log(3),1.).mean(axis=2)
        fused=.5*(fused+merge(distances[:,:-1],distances[:,-1],self.ctx.classic.names==card['name']))
        winner=int(np.argmin(fused));far=np.linalg.norm(centers-centers[winner],axis=1)>=.10
        gap=float(np.min(fused[far])-fused[winner]) if np.any(far) else .15
        expected=winner if fused[winner]+.20*max(0.,.15-gap)<=cut else -1
        index=[(p,j) for p in planes for j in range(len(cache[p]['center']))]
        got=-1 if result is None else index.index((result[0]['plane'],result[0]['local']))
        if self.wrapped.mode in ('full','reopen'):assert expected==got
        if self.wrapped.mode=='permanent' and got>=0:assert expected==got
        self.c['separate_full_rank_checks']+=1
        if got>=0:
            assert expected==got
            self.c['signed_index_checked']+=1
            self.held[result[1]['learned_source']]=deep[got].copy()
        return result

def run(a):
    traces=json.loads(gzip.decompress(a.trace.read_bytes()))['runs'];b=NativeBroker(a.work,a.geometry)
    verified=Counter()
    for room,old,cards,route,classic,_ in population(a.visual,a.work):
        ctx=Context(a.prep,room,classic);q='0.8';cut=json.loads((a.prep/'cutoffs'/f'{room}.json').read_bytes())[q]
        for bits,mode in [(0,'full'),(4,'permanent'),(8,'permanent'),(4,'reopen'),(8,'reopen')]:
            reader=PatrolReader(ctx,mode,bits);aud=Independent(ctx,reader)
            ep=instance(room,old,start(aud,cards,old,a.prep,room),route,b.day,aud,cut,'scope')
            gold=traces[f'{room}/{old}/{q}/{mode}/{bits}/scope']['episode']
            assert public_decision(ep)==public_decision(gold)
            verified.update(aud.c);verified['trajectory_matches']+=1
            if mode!='reopen':continue
            allowed=set(reader.actor.cached)
            with tempfile.TemporaryDirectory() as temp:
                limited=Files(bits,Path(temp),allowed);other=PatrolReader(ctx,'reopen',bits);other.archive=limited
                for k,v in zip(ctx.gkeys,ctx.enrollment):limited.register(k,v)
                other.actor=Actor(limited,'reopen','all')
                again=instance(room,old,start(other,cards,old,a.prep,room),route,b.day,other,cut,'scope')
                assert public_decision(gold)==public_decision(again) and limited.read==limited.wrote==allowed
                verified['fine_files_available']+=len(allowed)
                verified['fine_files_absent']+=len(set(limited.full_size)-allowed)
                verified['restricted_replays']+=1
        print(room,old,flush=True)
    a.out.write_text(json.dumps(dict(counts=verified,trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest()),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','visual','geometry','prep','trace','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
