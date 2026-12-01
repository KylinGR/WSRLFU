"""Replay learned feature certificates against sealed HSR room-held-out decisions."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hsr_pretrained_receipts'))
from compare import Provider,read,choose,minimum,matrix
from codec import encode,support,wire

MODES=('reopen','permanent','naive')
EPS=2e-6


def fusion(positive,negative,h):
    return .5*(positive+.30*np.maximum(0,.15-(negative-positive))+h)


def proxy(dist,labels,h):
    pos=np.minimum(dist[:,-1],minimum(dist[:,:-1],labels))
    neg=minimum(dist[:,:-1],~labels)
    return fusion(pos,neg,h)


def certify(lo,hi,far,cut):
    eligible=lo<=hi.min()+EPS
    active=np.where(eligible)[0]
    plausible=[]
    for i in active:
        conf=lo[i]
        if np.any(far[i]):
            conf+=.2*max(0.,.15+lo[i]-hi[far[i]].min())
        if conf<=cut+EPS:plausible.append(i)
    if not plausible:return -1,eligible
    if len(active)==1:
        i=active[0]; conf=hi[i]
        if np.any(far[i]):
            conf+=.2*max(0.,.15+hi[i]-lo[far[i]].min())
        if conf<cut-EPS:return int(i),eligible
    return None,eligible


def score_interval(lo,hi,label,h):
    low_positive=np.minimum(lo[:,-1],minimum(lo[:,:-1],label))
    high_positive=np.minimum(hi[:,-1],minimum(hi[:,:-1],label))
    low_neg=minimum(lo[:,:-1],~label);high_neg=minimum(hi[:,:-1],~label)
    return fusion(low_positive,high_neg,h)-EPS,fusion(high_positive,low_neg,h)+EPS


def decision(score,centers,cut):
    p=choose(score,centers)
    return p[0] if p is not None and p[2]<=cut else -1


class Archive:
    def __init__(self,raw,bits):
        self.raw=raw
        self.full_size={k:len(wire(v.astype('<f4',copy=False).tobytes())) for k,v in raw.items()}
        self.packets={k:encode(v,bits) for k,v in raw.items()}
        self.packet_size={k:tuple(len(wire(p)) for p in packets) for k,packets in self.packets.items()}

    def exact(self,k,permitted):
        if not permitted:raise PermissionError('coarse-only policy attempted a fine read')
        return self.raw[k].copy()


class Actor:
    def __init__(self,archive,mode,scope):
        self.full_size=archive.full_size;self.packet_size=archive.packet_size
        self.grant=archive.exact if mode=='reopen' else None
        self.mode=mode;self.scope=scope;self.cached={}
        self.seen=set();self.charged_common=set();self.count=Counter()

    def pick(self,case,intervals,naive,common):
        t=case; keys=t['keys'];idx=t['cols'];lab=t['labels'];cut=t['cut']
        threshold_pick=lambda s:decision(s,t['ct'],cut)
        def native(v):
            return np.sqrt(np.maximum(0,1-np.clip(v,-1,1)))
        def exact_pick():
            # Preserve the baseline GEMM over the full ordered gallery, and GEMV on the dated exemplar.
            g=common if self.scope=='old' else native(t['x']@np.asarray([self.cached[k] for k in keys[:-1]]).T)
            old=native(t['x']@self.cached[keys[-1]])
            p=np.minimum(old,minimum(g,lab));n=minimum(g,~lab)
            return threshold_pick(fusion(p,n,t['h']))
        eligible_keys=keys if self.scope=='all' else keys[-1:]
        self.seen.update(eligible_keys)
        if self.scope=='old':self.charged_common.update(keys[:-1])
        if self.mode=='naive':
            approx=naive[:,idx]
            if self.scope=='old':approx=np.column_stack((common,approx[:,-1]))
            return threshold_pick(proxy(approx,lab,t['h']))
        low=np.array(intervals[0][:,idx],copy=True);high=np.array(intervals[1][:,idx],copy=True)
        if self.scope=='old':
            low[:,:-1]=common;high[:,:-1]=common
        free=np.array([k in eligible_keys and k not in self.cached for k in keys])
        def revise(j):
            v=self.cached[keys[j]]
            dot=t['x'].astype(float)@v.astype(float)
            # A single-column product can differ from the baseline's native gallery GEMM.
            d=np.sqrt(np.maximum(0,1-np.clip(dot,-1,1)))
            if j==len(keys)-1:
                d=native(t['x']@v);low[:,j]=high[:,j]=d
            else:
                from codec import DOT_GAMMA
                err=DOT_GAMMA*np.linalg.norm(t['x'].astype(float),axis=1)*np.linalg.norm(v.astype(float))+3e-11
                low[:,j]=np.maximum(0,np.sqrt(np.maximum(0,1-np.clip(dot+err,-1,1)))-3e-7)
                high[:,j]=np.sqrt(np.maximum(0,1-np.clip(dot-err,-1,1)))+3e-7
        for j,k in enumerate(keys):
            if k in self.cached:revise(j)
        opened=0
        while True:
            sl,sh=score_interval(low,high,lab,t['h'])
            picked,plausible=certify(sl,sh,t['far'],cut)
            if picked is not None:
                self.count['certified_by_intervals']+=1
                self.count['certified_without_new_grant']+=opened==0
                self.count['certified_without_any_exact_eligible']+=all(k not in self.cached for k in eligible_keys)
                return picked
            if self.mode=='permanent':
                self.count['ambiguous_open']+=1
                return -1
            if not free.any():
                self.count['full_native_fallback']+=1
                return exact_pick()
            # A nearest exemplar can matter only while its lower distance overlaps a group minimum upper bound.
            qpos=np.r_[lab,True]
            candidates=plausible|np.any(t['far'][plausible],axis=0)
            values=np.zeros(len(keys))
            for group in (qpos,~qpos):
                if not group.any():continue
                a=low[candidates][:,group];b=high[candidates][:,group]
                possible=a<=b.min(axis=1)[:,None]+EPS
                values[group]=np.where(possible,b-a,0).sum(axis=0)
            values[~free]=-np.inf
            j=int(np.argmax(values));key=keys[j];self.cached[key]=self.grant(key,True)
            free[j]=False;revise(j);opened+=1

    def costs(self):
        optimistic=self.mode=='naive';k=1 if optimistic else 0
        headers=sum(self.packet_size[key][k] for key in self.seen)
        base=sum(self.full_size[key] for key in self.seen)
        fine=sum(self.full_size[key] for key in self.cached)
        common=sum(self.full_size[key] for key in self.charged_common)
        return dict(self.count,eligible_records=len(self.seen),common_records=len(self.charged_common),
                    distinct_exact_reopened=len(self.cached),header_bytes=headers,exact_bytes=fine,eager_eligible_bytes=base,
                    additional_common_gallery_bytes=common,policy_read_bytes=headers+fine+common,
                    eager_read_bytes=base+common,registered_used_storage_bytes=headers+common+(base if self.mode=='reopen' else 0),
                    eligible_read_bytes=headers+fine)


def tickets(visual,encoded,room,provider,rooms,raw):
    grooms=[r for r in rooms if r!=room]
    ids=[];names=[]
    for r in grooms:
        for p in sorted((encoded/'cards'/r).glob('scene*.npz'),key=lambda p:int(p.stem[5:])):
            visit=int(p.stem[5:])
            for i,(m,v) in enumerate(provider.cards_on_date(r,visit)):
                ids.append((r,visit,i));names.append(m['name'])
    names=np.array(names)
    manual=[c for r in grooms for c in read(visual/'library'/f'{r}.json')]
    mn=np.array([c['name'] for c in manual])
    sealed=read(encoded/'seals'/f'{room}.json')
    cutoff=sealed['cuts']['fusion']['0.8'];assert cutoff is not None
    oldsealed={(d['old'],d['now'],d['name']):d['choices']['fusion/0.8/operating'] for d in sealed['held']}
    for f in sorted((visual/'dispatch'/room).glob('*.json')):
        old,now=map(int,f.stem.split('_'))
        feat,x=provider.candidates(room,now);old_meta=provider.cards_on_date(room,old)
        extra=[(room,old,i) for i in range(len(old_meta))]
        allkeys=ids+extra
        g=matrix(feat,manual)[2];ct=feat['center']
        assert len(x)>0
        far=np.linalg.norm(ct[:,None,:]-ct[None,:,:],axis=2)>=.10
        current=[]
        for card in read(f):
            name=card['name']
            hit=[i for i,(m,v) in enumerate(old_meta) if m['name']==name and m['p']==card['plane'] and np.allclose(m['xy'],card['xy'],rtol=0,atol=1e-8)]
            assert len(hit)==1
            hand=matrix(feat,[card])[2][:,0]
            pos=np.minimum(hand,minimum(g,mn==name));neg=minimum(g,mn!=name)
            h=pos+.30*np.maximum(0,.15-(neg-pos))
            prior=oldsealed[old,now,name]
            current.append(dict(keys=ids+[extra[hit[0]]],cols=list(range(len(ids)))+[len(ids)+hit[0]],labels=names==name,
              ct=ct,far=far,x=x,cut=cutoff,h=h,expected=prior if prior is not None else -1,room=room,old=old,now=now,name=name))
        yield allkeys,len(ids),x,current

def execute(visual,encoded,out):
    provider=Provider(visual,encoded)
    rooms=sorted(p.name for p in (visual/'dispatch').iterdir() if p.is_dir())
    raw={}
    for p in sorted((encoded/'cards').rglob('scene*.npz')):
        room=p.parent.name;visit=int(p.stem[5:])
        for i,(m,v) in enumerate(provider.cards_on_date(room,visit)):
            raw[room,visit,i]=v
    reference=read(HERE.parent/'hsr_pretrained_receipts'/'results.json')
    assert all(hashlib.sha256((encoded/'seals'/f'{r}.json').read_bytes()).hexdigest()==reference['sealed_decision_sha256'][r] for r in rooms)
    trace=[];summary=defaultdict(Counter);by_room=defaultdict(dict)
    targets={r:[] for r in rooms}
    from compare import Evaluator
    evaluator=Evaluator(visual/'evaluation',visual/'candidates',rooms)
    domain_checks=Counter();worst=Counter()
    for b in (2,4,8):
        archive=Archive(raw,b)
        for room in rooms:
            actors={(scope,mode):Actor(archive,mode,scope) for scope in ('all','old') for mode in MODES}
            for ks,ngal,x,pop in tickets(visual,encoded,room,provider,rooms,raw):
                packets=[archive.packets[k][0] for k in ks]
                lo,hi,naive=support(x,packets,b)
                np.testing.assert_allclose(naive,support(x,[archive.packets[k][1] for k in ks],b,True),atol=0,rtol=0)
                # Parent gallery is shared only in the old-only intervention. Eager tests run in a separate path.
                exact_gallery=np.sqrt(np.maximum(0,1-np.clip(x@np.asarray([raw[k] for k in ks[:ngal]]).T,-1,1)))
                exact_old=np.column_stack([np.sqrt(np.maximum(0,1-np.clip(x@raw[k],-1,1))) for k in ks[ngal:]])
                truth=np.column_stack((exact_gallery,exact_old))
                assert np.all(lo<=truth) and np.all(truth<=hi)
                domain_checks[str(b)]+=int(truth.size)
                for c in pop:
                    col=c['cols'][-1]-ngal
                    positive=np.minimum(exact_old[:,col],minimum(exact_gallery,c['labels']))
                    negative=minimum(exact_gallery,~c['labels'])
                    expected=decision(fusion(positive,negative,c['h']),c['ct'],c['cut'])
                    reference_choice=c.pop('expected')
                    assert expected==reference_choice,(room,c['name'],expected,reference_choice)
                    if b==2:targets[room].append(expected)
                    for (scope,mode),actor in actors.items():
                        got=actor.pick(c,(lo,hi) if mode!='naive' else None,naive if mode=='naive' else None,exact_gallery if scope=='old' else None)
                        if mode=='reopen':assert got==expected,(b,room,scope,c['name'],got,expected)
                        if mode=='permanent':assert got in (-1,expected)
                        state=evaluator.state(c,got if got>=0 else None)[0]
                        actor.count.update(calls=1,exact_output_matches=got==expected,changed_output=got!=expected,
                           dropped_exact_signature=expected>=0 and got<0,extra_signature=expected<0 and got>=0,
                           different_proposal_both_signed=expected>=0 and got>=0 and got!=expected,signatures=got>=0)
                        actor.count['native_'+state]+=1
                        trace.append([b,room,c['old'],c['now'],scope,mode,c['name'],expected,got])
            for (scope,mode),actor in actors.items():
                key=f'{b}/{scope}/{mode}';cost=actor.costs()
                by_room[room][key]=cost;summary[key].update(cost)
            print('completed',b,room,flush=True)
    seals={r:hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest() for r,v in targets.items()}
    output=dict(arms=summary,by_room=by_room,stored_source_dtype='float32',
      independently_checked_original_distance_enclosures=domain_checks,
      sealed_output_sha256=reference['sealed_decision_sha256'],decision_equivalence_digest=seals,
      all_arm_event_sha256=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest())
    out.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('visual','encoded','out'):parser.add_argument(name,type=Path)
    a=parser.parse_args();execute(a.visual,a.encoded,a.out)
