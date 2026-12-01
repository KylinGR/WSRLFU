"""Paired tier-versus-action certificate and exact-header counterexamples on purchased views."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from optics import Gallery,codec,read
from prepare import GROUPS
from search import STOP,OPEN,next_move


def tier(score,sign,track):
    if score>=sign:return 'sign'
    if score>=track:return 'track'
    return 'search'


def output(kind,follow,explore):
    return STOP if kind=='sign' else (follow if kind=='track' else explore)


def possibilities(low,high,sign,track):
    values=[low,high]
    values.extend(x for x in (sign,track) if low<=x<=high)
    return {tier(x,sign,track) for x in values}


class Witnesses:
    def __init__(self,gal):self.g=gal

    @lru_cache(maxsize=120000)
    def extreme(self,feature,key,b,direction):
        x=self.g.vectors.get(feature);v=self.g.vectors.get(key)
        packet,_=self.g.header(key,b)
        code=codec.unpack_codes(packet[:codec.DIM*b//8],b).astype(int)
        ids=code+np.arange(codec.BLOCKS)[:,None]*(1<<b)
        ids=ids.ravel();byx=np.lexsort((x,ids))
        def dot(a):return float(np.clip(np.dot(x,a),-1,1))
        current=v.copy()
        # Rearrangement inequality yields the two extrema over the per-cell permutations.
        # Test the actual binary header again: sums rounded after reordering can change the last bit.
        candidate=v.copy();candidate[byx]=v[np.lexsort((v if direction>0 else -v,ids))]
        if codec.encode(candidate,b)[0]==packet:
            return dot(candidate),hashlib.sha256(candidate.tobytes()).hexdigest()
        for j in range(codec.BLOCKS):
            sl=slice(j*codec.STEP,(j+1)*codec.STEP)
            changed=current.copy();changed[sl]=candidate[sl]
            if codec.encode(changed,b)[0]==packet:
                current=changed
        assert codec.encode(current,b)[0]==packet
        return dot(current),hashlib.sha256(current.tobytes()).hexdigest()

    @lru_cache(maxsize=120000)
    def prove(self,feature,keys,locked,b,score,sign,track):
        native=[self.g.exact(feature,k) for k in keys];full=.5*(score+max(native))
        before=tier(full,sign,track)
        assert before in ('track','search')
        vals=native.copy();changes=[]
        boundlo,boundhi,_=self.g.interval(feature,keys,b)
        boundary=2*track-score
        if before=='search':
            for j in sorted(range(len(keys)),key=lambda j:-boundhi[j]):
                if j in locked or boundhi[j]<boundary:continue
                v,digest=self.extreme(feature,keys[j],b,1)
                if v>=boundary:
                    vals[j]=v;changes.append((j,digest));break
        else:
            for j,v in enumerate(native):
                if v<boundary:continue
                if j in locked or boundlo[j]>=boundary:return None
                w,digest=self.extreme(feature,keys[j],b,-1)
                if w>=boundary:return None
                vals[j]=w;changes.append((j,digest))
        after=.5*(score+max(vals))
        if {before,tier(after,sign,track)}!={'search','track'}:return None
        assert changes
        return full,after,tuple(changes)


def run(work,trace,out):
    g=Gallery(work);w=Witnesses(g);view=read(work/'test_actor.json');cal=read(work/'fit.json')['fusion']
    jobs=read(work/'test_jobs.json');book=[(group,*row) for group in GROUPS for row in jobs[group]]
    sealed=json.loads(gzip.decompress(trace.read_bytes()));report={};examples={};uniqueproof=set()
    for op in ('f1','p80'):
        sign=cal[op];track=cal['track'];ref=sealed[f'{op}/0/full/cold']
        for b in (2,4,8):
            for cache in ('cold','shared'):
                denom=f'{op}/{b}/{cache}';acc={k:Counter() for k in ('tier','action')}
                for requirement in ('tier','action'):
                    counts=acc[requirement];universal=set();globhead=set();distinct=set()
                    for idx,((group,s,_,obj,start),entry) in enumerate(zip(book,ref)):
                        refs=g.keys(obj);heard=universal if cache=='shared' else set()
                        visits=Counter();heads=set();new=set()
                        for step,(frame,expected,box) in enumerate(entry['events']):
                            counts['first_decisions' if step==0 else 'followup_decisions']+=1
                            visits[frame]+=1;row=view[s][frame];edges=row['edges']
                            explore=next_move(edges,visits,'forward') if step<12 else OPEN
                            cand=row['proposals'].get(str(obj))
                            if not cand or not cand[2] or not refs:
                                assert explore==expected;continue
                            score,bb,feature=cand;cx=.5*(bb[0]+bb[2]);heads.update(refs)
                            pref='rotate_ccw' if cx<640 else ('rotate_cw' if cx>1280 else 'forward')
                            follow=next_move(edges,visits,pref) if step<12 else OPEN
                            lo,hi,_=g.interval(feature,refs,b);lo=lo.copy();hi=hi.copy()
                            for j,k in enumerate(refs):
                                if k in heard:lo[j]=hi[j]=g.exact(feature,k)
                            while True:
                                options=possibilities(.5*(score+lo.max()),.5*(score+hi.max()),sign,track)
                                actions={output(kind,follow,explore) for kind in options}
                                if len(options)==1 or (requirement=='action' and len(actions)==1):
                                    assert actions=={expected}
                                    if len(options)>1:
                                        assert options=={'search','track'} and follow==explore
                                        prefix='terminal' if expected==OPEN else 'physical'
                                        counts[prefix+'_unresolved_tier_decisions']+=1
                                        if prefix=='physical':
                                            counts['first_uncertain_motion' if step==0 else 'followup_uncertain_motion']+=1
                                            counts['physical_multiple_available_successors']+=len(set(edges.values()))>=2
                                            counts['physical_different_preferred_heading']+=pref!='forward'
                                            locked=tuple(j for j,k in enumerate(refs) if k in heard)
                                            witness=w.prove(feature,refs,locked,b,score,sign,track)
                                            if witness:
                                                counts['witnessed_opposite_tier_physical']+=1
                                                counts['witnessed_multiple_available_successors']+=len(set(edges.values()))>=2
                                                counts['witnessed_different_preferred_heading']+=pref!='forward'
                                                ident=(s,frame,obj,b,op,locked,expected)
                                                uniqueproof.add(ident)
                                                for example_key in ([denom,denom+'/different-preference'] if pref!='forward' else [denom]):
                                                    if example_key in examples:continue
                                                    a,c,mods=witness
                                                    examples[example_key]=dict(source_episode_index=idx,step=step,source_room=s,
                                                      object_id=obj,start=start,current=frame,next=expected,cutoff=track,report_cutoff=sign,
                                                      native_score=a,alternative_score=c,changed_gallery_records=len(mods),altered_template_indices=[j for j,h in mods],
                                                      exact_locked_indices=locked,source_candidate_confidence=score,
                                                      available_distinct_successors=len(set(edges.values())),tracking_preference=pref,
                                                      alternative_vector_sha256=[h for j,h in mods],unchanged_headers_sha256=[
                                                      hashlib.sha256(g.header(refs[j],b)[0]).hexdigest() for j,h in mods])
                                            else:counts['outer_only_physical']+=1
                                    break
                                candidates=[j for j,k in enumerate(refs) if k not in heard]
                                assert candidates
                                j=max(candidates,key=lambda j:(hi[j],-j));k=refs[j];heard.add(k);new.add(k)
                                lo[j]=hi[j]=g.exact(feature,k)
                        counts['matched_episodes']+=1
                        hh=heads-globhead if cache=='shared' else heads
                        counts['header_bytes']+=sum(g.price(k,b,'reopen') for k in hh)
                        counts['fine_bytes']+=sum(g.price(k,b,'full') for k in new)
                        counts['fine_grants']+=len(new);counts['jobs_with_new_grant']+=bool(new)
                        distinct.update(new);globhead.update(heads)
                    counts['distinct_granted_templates']=len(distinct)
                    counts['all_read_bytes']=counts['header_bytes']+counts['fine_bytes']
                assert acc['action']['all_read_bytes']==read_results[denom]['cohorts']['all']['read_bytes']
                report[denom]=acc
                print(denom,dict(acc['action']),dict(acc['tier']),flush=True)
    out.write_text(json.dumps(dict(arms=report,examples=examples,distinct_witness_state_identifiers=len(uniqueproof),
       frozen_camera_action_sha256=hashlib.sha256(trace.read_bytes()).hexdigest()),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','trace','original_results','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    read_results={f'{op}/{b}/{c.split("/")[-1]}':r for c,r in read(a.original_results)['arms'].items()
                  for op,b,m,_ in [c.split('/')] if m=='reopen'}
    run(a.work,a.trace,a.out)
