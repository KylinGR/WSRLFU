"""Audit cold appearance indistinguishability with the actual bytes transmitted by each reader."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from ambiguity import permitted,bounds,outcomes
from run import NativeBroker,population,instance,public_decision,minimum
from partial import BLOCKS,GroupStore,scores,definite
from quantized import pack

SMOOTH = .68*np.eye(12)+.16*(np.roll(np.eye(12),1,axis=0)+np.roll(np.eye(12),-1,axis=0))
INVERSE = np.linalg.inv(SMOOTH)


def wire(z,bits):
    if not bits:
        moments=GroupStore().register('candidate',z)
        return np.asarray(moments,dtype='<f8').tobytes()
    levels=(1<<bits)-1
    q=np.clip(np.rint(z*levels),0,levels).astype('u1')
    radius=float(np.linalg.norm(z-q/levels))
    return pack(q,bits)+np.asarray(radius,dtype='<f8').tobytes()


def native(counts):
    raw=counts[:72].astype(float).reshape(12,2,3)
    smooth=.68*raw+.16*(np.roll(raw,1,axis=0)+np.roll(raw,-1,axis=0))
    normalized=np.r_[smooth.ravel(),counts[72:]]
    return np.sqrt(normalized/max(1.,normalized.sum()))


def recover(z,n):
    weights=z*z*n
    inverse=np.r_[(INVERSE@weights[:72].reshape(12,6)).ravel(),weights[72:]]
    integer=np.rint(inverse).astype(np.int64)
    if integer.min()<0 or integer.sum()!=n or np.max(abs(inverse-integer))>1e-6:return None
    if native(integer).tobytes()!=z.tobytes():return None
    return integer


def physical_family(integer):
    prior=integer[:72].reshape(12,6)
    gray=integer[72:]
    variants=[];recipes=[]
    for flip in (0,1):
        for shift in range(12):
            if not flip and not shift:continue
            image=np.roll(prior[::-1] if flip else prior,shift,axis=0)
            variants.append(native(np.r_[image.ravel(),gray]));recipes.append(['hue',flip,shift])
    for i in range(6):
        for j in range(i+1,6):
            transformed=prior.copy();transformed[:,[i,j]]=prior[:,[j,i]]
            variants.append(native(np.r_[transformed.ravel(),gray]));recipes.append(['chrom',i,j])
    for i in range(5):
        for j in range(i+1,5):
            changed=gray.copy();changed[i],changed[j]=gray[j],gray[i]
            variants.append(native(np.r_[prior.ravel(),changed]));recipes.append(['gray',i,j])
    return np.stack(variants),recipes


def sorted_family(z,x,bits):
    groups,_=permitted(z,bits)
    alts=np.tile(z,(2*len(x),1))
    for group in groups:
        indices=group[np.argsort(x[:,group],axis=1,kind='stable')]
        vals=np.sort(z[group])
        rr=np.arange(len(x))[:,None]
        alts[rr,indices]=vals
        alts[rr+len(x),indices]=vals[::-1]
    return alts,[['sort',j%len(x),j<len(x)] for j in range(2*len(x))]


@lru_cache(maxsize=64)
def sizes(visual,room,date):
    with np.load(visual/'candidates'/room/f'scene{date}.npz',allow_pickle=False) as archive:
        nums=archive['plane'];lens=np.diff(archive['offsets'])
    return {int(p):lens[nums==p] for p in np.unique(nums)}


class Audit:
    def __init__(self,classic,cards,room,old,visual):
        self.classic=classic;self.old=old;self.visual=visual
        self.sources={id(c):('initial',room,old,c['name'],c['n']) for c in cards}
        self.alive=list(cards);self.used=Counter();self.calls=Counter();self.rows=[]
        self.feature_bank={}

    def pick(self,cache,room,date,card,cut):
        original=self.classic.pick(cache,room,date,card,cut)
        if original:
            pick,new=original;p,k=pick['plane'],pick['local']
            n=int(sizes(self.visual,room,date)[p][k])
            self.sources[id(new)]=('written',room,date,p,k,n);self.alive.append(new)
        keys=[p for p in sorted(cache) if len(cache[p]['center'])]
        if not keys or cut is None:return original
        src=self.sources[id(card)];key=(card['name'],src)
        first=self.used[key]==0;self.used[key]+=1
        self.calls[date,card['name']]+=1
        z=np.array(card['h'],dtype=float);n=src[-1]
        if key not in self.feature_bank:
            counts=recover(z,n)
            self.feature_bank[key]=(counts,physical_family(counts) if counts is not None else None)
        counts,physical=self.feature_bank[key]
        features=[cache[p] for p in keys];xy,x,shape=[np.concatenate([f[s] for f in features]) for s in ('center','hist','shape')]
        positions=[(p,j) for p in keys for j in range(len(cache[p]['center']))]
        raw=-1 if original is None else positions.index((original[0]['plane'],original[0]['local']))
        mat=np.concatenate([self.classic.by_cloud[room,date,p] for p in keys])
        target=self.classic.names==card['name'];pos=minimum(mat,target);neg=minimum(mat,~target)
        dist=np.minimum(abs(np.log((shape+.02)/(np.array(card['s'])+.02)))/np.log(3),1).mean(axis=1)
        def decisions(alts):return outcomes(scores(x@alts.T,dist[:,None],pos[:,None],neg[:,None]),xy,cut)
        assert decisions(z[None,:])[0]==raw
        native_outcomes=decisions(physical[0]) if physical is not None else None
        for bits in (0,1,2,4,8):
            kind=str(bits) if bits else 'blocks';h=wire(z,bits)
            lo,hi=bounds(z,x,bits)
            cert=definite(scores(hi,dist,pos,neg),scores(lo,dist,pos,neg),xy,cut)
            row=dict(kind=kind,room=room,anchor=self.old,visit=date,name=card['name'],call=self.calls[date,card['name']],
                     source=list(src[:-1]),count=n,first_use=first,original_hist_reconstructed=counts is not None,
                     full=raw,certificate=cert is not None,header_sha256=sha256(h).hexdigest())
            witnesses={}
            if cert is not None: assert cert==raw
            else:
                alts,recipes=sorted_family(z,x,bits); switched=np.flatnonzero(decisions(alts)!=raw)
                row['tolerant_sort_switch']=bool(len(switched))
                for bank,descs,changed,guaranteed in ((alts,recipes,switched,False),
                         ((physical[0] if physical else []),(physical[1] if physical else []),
                          (np.flatnonzero(native_outcomes!=raw) if physical else []),True)):
                    for k in changed:
                        a=bank[k]
                        if wire(a,bits)!=h:continue
                        is_native=guaranteed or (counts is not None and recover(a,n) is not None)
                        if 'wire' in witnesses and ('native' in witnesses or not is_native):continue
                        answer=self.classic.pick(cache,room,date,dict(card,h=a.tolist()),cut)
                        actual=-1 if answer is None else positions.index((answer[0]['plane'],answer[0]['local']))
                        if actual==raw:continue
                        witness=dict(recipe=descs[k],alternative=actual,alt_sha256=sha256(a.astype('<f8').tobytes()).hexdigest())
                        witnesses.setdefault('wire',witness)
                        if is_native:witnesses.setdefault('native',witness)
                        if len(witnesses)==2:break
                    if len(witnesses)==2:break
            row['witnesses']=witnesses
            self.rows.append(row)
        return original


def run(work,visual,geometry,prior):
    broker=NativeBroker(work,geometry);rows=[]
    reference=json.loads(gzip.decompress(prior.read_bytes()))['runs']
    for room,old,cards,route,classic,cuts in population(visual,work):
        reader=Audit(classic,cards,room,old,visual)
        ep=instance(room,old,cards,route,broker.day,reader,cuts['0.8'],'scope')
        assert public_decision(ep)==public_decision(reference[f'0.8|scope|{room}|{old}'])
        rows.extend(reader.rows)
    counts=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        slices=['all']
        if r['first_use']:
            slices.extend(['first_use','first_'+r['source'][0]])
        for col in slices:
            c=counts[col][r['kind']]
            c.update(calls=1,certified=r['certificate'],tolerant_sort_switch=r.get('tolerant_sort_switch',False),
                     exact_pair='wire' in r['witnesses'],integer_descriptor_pair='native' in r['witnesses'],
                     original_hist_reconstructed=r['original_hist_reconstructed'])
    return counts,rows,broker.read_count


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('work','visual','geometry','prior','summary','witnesses'):cli.add_argument(k,type=Path)
    a=cli.parse_args();counts,rows,grants=run(a.work,a.visual,a.geometry,a.prior)
    data=json.dumps(rows,sort_keys=True,separators=(',',':')).encode();compressed=gzip.compress(data,mtime=0)
    a.witnesses.write_bytes(compressed)
    out=dict(counts=counts,original_support_reads=grants,witness_sha256=sha256(compressed).hexdigest())
    a.summary.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
