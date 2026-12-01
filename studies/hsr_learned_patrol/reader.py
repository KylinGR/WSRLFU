"""Closed-loop learned-template reads and writes on explicitly acquired native surfaces."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'hsr_learned_partial'))
import experiment as certified
from codec import encode,support,wire
from rank import choose,minimum

def native(dot):return np.sqrt(np.maximum(0,1-np.clip(dot,-1,1)))

class DynamicArchive:
    def __init__(self,mode,bits):
        self.mode=mode;self.bits=bits;self.raw={};self.packets={};self.full_size={};self.packet_size={}
    def register(self,key,x):
        if key in self.full_size:return
        self.full_size[key]=len(wire(np.asarray(x,dtype='<f4').tobytes()))
        if self.mode in ('full','reopen'):self.raw[key]=x.copy()
        if self.mode!='full':
            packet=encode(x,self.bits);self.packets[key]=packet
            self.packet_size[key]=tuple(len(wire(item)) for item in packet)
    def exact(self,key,permitted):
        if self.mode!='reopen' or not permitted:raise PermissionError(key)
        return self.raw[key].copy()

class Context:
    def __init__(self,root,room,classic):
        self.root=root;self.room=room;self.classic=classic
        self.gkeys=[];labels=[];self.enrollment=[]
        for p in sorted((root/'library').glob('*.npz')):
            if p.stem==room:continue
            with np.load(p) as d:
                for j,(name,x) in enumerate(zip(d['names'],d['emb'])):
                    self.gkeys.append(f'gallery/{p.stem}/{j}')
                    labels.append(name);self.enrollment.append(x)
        self.labels=np.asarray(labels);self.enrollment=np.asarray(self.enrollment)
        self.purchased={};self.gbounds={}
    def current(self,room,visit,p,feat):
        key=(room,visit,p)
        if key not in self.purchased:
            with np.load(self.root/'surfaces'/room/str(visit)/f'{p}.npz') as f:
                np.testing.assert_allclose(f['center'],feat['center'],atol=1e-8,rtol=0)
                self.purchased[key]=f['emb'].copy()
        return self.purchased[key]
    def gallery_bounds(self,visit,p,x,archive):
        key=(visit,p,archive.bits,archive.mode=='naive')
        if key not in self.gbounds:
            fast=archive.mode=='naive'
            packets=[archive.packets[k][int(fast)] for k in self.gkeys]
            val=support(x,packets,archive.bits,naive=fast)
            self.gbounds[key]=([None,None,val] if fast else list(val))
        return self.gbounds[key]

class PatrolReader:
    def __init__(self,ctx,mode,bits=8):
        self.ctx=ctx;self.mode=mode;self.bits=bits;self.archive=DynamicArchive(mode,bits)
        for k,v in zip(ctx.gkeys,ctx.enrollment):self.archive.register(k,v)
        self.actor=None if mode=='full' else certified.Actor(self.archive,mode,'all')
        self.seen=set();self.writes=set();self.queried_updates=set();self.exact_events=Counter();self.records=[]
    def register(self,origin,card,learned):
        self.archive.register(origin,learned)
        return {**card,'learned_source':origin}
    def pick(self,cache,room,date,card,cut):
        planes=[p for p in sorted(cache) if len(cache[p]['center'])]
        if cut is None or not planes:return None
        history=card['learned_source'];keys=self.ctx.gkeys+[history]
        self.seen.update(keys)
        if history.startswith('new/'):self.queried_updates.add(history)
        xs=[self.ctx.current(room,date,p,cache[p]) for p in planes]
        x=np.concatenate(xs);ct=np.concatenate([cache[p]['center'] for p in planes])
        manual=np.concatenate([self.ctx.classic.score(room,date,p,cache[p],card) for p in planes])
        matching=self.ctx.labels==card['name']
        if self.mode=='full':
            raw=self.archive.raw
            gv=native(x@np.asarray([raw[k] for k in keys[:-1]]).T)
            old=native(x@raw[history])
            s=certified.fusion(np.minimum(old,minimum(gv,matching)),minimum(gv,~matching),manual)
            j=certified.decision(s,ct,cut)
        else:
            fast=self.mode=='naive'
            gal=[self.ctx.gallery_bounds(date,p,v,self.archive) for p,v in zip(planes,xs)]
            col=support(x,[self.archive.packets[history][int(fast)]],self.bits,naive=fast)
            if fast:col=[None,None,col]
            packed=[None if fast and i<2 else np.column_stack((np.concatenate([g[i] for g in gal]),col[i])) for i in range(3)]
            case=dict(keys=keys,cols=np.arange(len(keys)),labels=matching,cut=cut,
                      x=x,ct=ct,far=np.linalg.norm(ct[:,None]-ct[None,:],axis=-1)>=.10,h=manual)
            before=set(self.actor.cached)
            j=self.actor.pick(case,packed[:2],packed[2],None)
            self.exact_events.update('written' if k.startswith('new/') else ('initial' if k.startswith('old/') else 'gallery')
                                     for k in self.actor.cached.keys()-before)
        self.records.append((history,int(j)))
        if j<0:return None
        p,i=[(p,i) for p in planes for i in range(len(cache[p]['center']))][j]
        f=cache[p];key=f'new/{room}/{date}/{p}/{i}';self.writes.add(key)
        pick=dict(plane=p,local=i,xy=ct[j].tolist(),score=None,confidence=None)
        nc=dict(name=card['name'],plane=p,xy=pick['xy'],s=f['shape'][i].tolist(),h=f['hist'][i].tolist())
        return pick,self.register(key,nc,x[j])
    def costs(self):
        if self.mode=='full':
            b=sum(self.archive.full_size[k] for k in self.seen)
            c=Counter(dict(policy_read_bytes=b,eager_read_bytes=b))
        else:c=Counter(self.actor.costs())
        if self.mode not in ('full','reopen'):assert not self.archive.raw
        c.update(learned_calls=len(self.records),created=len(self.writes),queried_replacements=len(self.queried_updates),
                 calls_using_replacement=sum(k.startswith('new/') for k,_ in self.records),new_exact_reads=self.exact_events['written'])
        return c
