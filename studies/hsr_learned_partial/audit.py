"""Audit corpus dtype, signed-compatible alternatives, actual fine reads, and per-room decisions."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import zlib
import numpy as np

import experiment as ex
from codec import BLOCKS,DIM,STEP,encode,parse,support


def alternatives(v,decoded,random):
    q,lo,hi,norm,radius=decoded
    base=v.astype(float).reshape(BLOCKS,STEP);out=base.copy();changed=0
    for j,(x,center) in enumerate(zip(base,q)):
        # Preserve min/max coordinates exactly. Rotate in the remaining plane, keeping
        # both norms and all scalar quantizer cells unchanged.
        keep=(x>x.min())&(x<x.max())
        vec=x[keep];axis=center[keep]
        an=np.linalg.norm(axis)
        if an==0 or len(vec)<4:continue
        axis=axis/an;parallel=axis*np.dot(vec,axis)
        perp=vec-parallel;pn=np.linalg.norm(perp)
        if pn<1e-10:continue
        unit=perp/pn;r=random.normal(size=len(unit))
        r-=axis*np.dot(r,axis)+unit*np.dot(r,unit);r/=np.linalg.norm(r)
        for step in (2.**-k for k in range(3,24)):
            w=x.copy();w[keep]=parallel+pn*(np.cos(step)*unit+np.sin(step)*r)
            if np.all(w>=lo[j]) and np.all(w<=hi[j]):
                np.testing.assert_allclose(np.linalg.norm(w),norm[j],rtol=0,atol=1e-12)
                np.testing.assert_allclose(np.linalg.norm(w-center),radius[j],rtol=0,atol=1e-12)
                out[j]=w;changed+=1;break
    assert changed
    return out.ravel()


def check(visual,encoded,output):
    expected=ex.read(output)
    meta={}
    costs=defaultdict(Counter)
    refs={}
    for p in sorted((encoded/'seals').glob('*.json')):
        room=p.stem
        for r in ex.read(p)['held']:
            refs[(room,r['old'],r['now'],r['name'])]=r['choices']['fusion/0.8/operating']
    raw={}
    for p in sorted((encoded/'cards').rglob('scene*.npz')):
        with np.load(p) as d:vec=d['emb']
        for i,v in enumerate(vec):
            assert v.dtype==np.float32 and v.shape==(384,)
            raw[p.parent.name,int(p.stem[5:]),i]=v
    current=[]
    for p in sorted((encoded/'proposals').rglob('scene*.npz')):
        with np.load(p) as d:current.append(d['emb'])
    queries=np.concatenate(current)[::29]
    random=np.random.default_rng(382738)
    challenge=Counter()
    for bits in (2,4,8):
        for key,v in sorted(raw.items())[::4]:
            packet,_=encode(v,bits)
            q=parse(packet,bits)
            alt=alternatives(v,q,random)
            for x in (queries,-queries):
                lo,hi,_=support(x,[packet],bits)
                mc=np.sqrt(np.maximum(0,1-np.clip(x.astype(float)@alt,-1,1)))
                assert np.all(lo[:,0]<=mc) and np.all(hi[:,0]>=mc)
                challenge[str(bits)]+=len(mc)
    official_pick=ex.Actor.pick;official_grant=ex.Archive.exact
    seen=defaultdict(set);consulted=defaultdict(set);charged_common=defaultdict(set)
    active=None
    def measured_grant(arc,k,allowed):
        assert active is not None and active.mode=='reopen' and k not in seen[active]
        seen[active].add(k)
        return official_grant(arc,k,allowed)
    def measured_pick(actor,c,intervals,naive,common):
        nonlocal active
        assert 'expected' not in c and not hasattr(actor,'archive')
        assert (actor.grant is None)==(actor.mode!='reopen')
        assert (common is None)==(actor.scope=='all')
        assert (intervals is None)==(actor.mode=='naive')
        assert (naive is None)==(actor.mode!='naive')
        keys=c['keys'];ids=keys if actor.scope=='all' else keys[-1:]
        consulted[actor].update(ids)
        if actor.scope=='old':charged_common[actor].update(keys[:-1])
        active=actor
        try:pick=official_pick(actor,c,intervals,naive,common)
        finally:active=None
        baseline=refs[c['room'],c['old'],c['now'],c['name']]
        baseline=-1 if baseline is None else baseline
        if actor.mode=='reopen':assert pick==baseline
        if actor.mode=='permanent':assert pick in (-1,baseline)
        # infer bits from non-compressed codec dimensions once and cross-check source width independently
        counts=costs[actor];counts['decision_checks']+=1
        counts['changed']+=pick!=baseline
        meta[actor]=c['room']
        return pick
    ex.Archive.exact=measured_grant;ex.Actor.pick=measured_pick
    try:
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'new.json';ex.execute(visual,encoded,f)
            assert f.read_bytes()==output.read_bytes()
    finally:
        ex.Archive.exact=official_grant;ex.Actor.pick=official_pick
    wire=lambda data:1+min(len(data),len(zlib.compress(data,6)))
    tokens=Counter();events=Counter()
    for actor,room in meta.items():
        keys=consulted[actor];catalog=sorted(keys); mode=actor.mode
        # Every bit width yields a distinct first-record size in this corpus.
        k=catalog[0]
        bits=next(b for b in (2,4,8) if wire(encode(raw[k],b)[mode=='naive'])==actor.packet_size[k][mode=='naive'])
        row=expected['by_room'][room][f'{bits}/{actor.scope}/{mode}']
        f=sum(wire(raw[k].tobytes()) for k in seen[actor])
        h=sum(wire(encode(raw[k],bits)[mode=='naive']) for k in keys)
        common=sum(wire(raw[k].tobytes()) for k in charged_common[actor])
        assert (row['header_bytes'],row['exact_bytes'],row['additional_common_gallery_bytes'])==(h,f,common)
        assert row['changed_output']==costs[actor]['changed']
        assert row['distinct_exact_reopened']==len(seen[actor])
        tokens['recomputed_wire_records']+=len(keys)+len(seen[actor])+len(charged_common[actor])
        events['fine_grants']+=len(seen[actor]);events['decisions']+=costs[actor]['decision_checks']
    return dict(source_templates=len(raw),source_proposals=sum(map(len,current)),outer_scopes_strategies=len(meta),
                signed_alternative_distance_checks=challenge,raw_dtype='float32',observed_actor_events=events,
                independently_measured_record_costs=tokens['recomputed_wire_records'],reference_tickets=len(refs),
                results_sha256=hashlib.sha256(output.read_bytes()).hexdigest())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for f in ('visual','encoded','result','verification'):ap.add_argument(f,type=Path)
    a=ap.parse_args()
    a.verification.write_text(json.dumps(check(a.visual,a.encoded,a.result),sort_keys=True,indent=2)+'\n')
