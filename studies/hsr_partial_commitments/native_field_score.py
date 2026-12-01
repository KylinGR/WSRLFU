"""After sealing actor trajectories, score original point masks and same-input full answers."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

from fields import OPEN,wire_bounds,project,outer_set,scores
from verify_wire import header,alternative,decision,native,integers,named_dist
from audit_independent import GrantStore,MaskAudit,decode_pcd,pcd_member,table_member,one_table
import geometry
from matplotlib.colors import rgb_to_hsv
from broker import load


class NativeScorer:
    def __init__(self,archive,visual,temp):
        self.data=archive;self.visual=visual
        self.store=GrantStore(archive,visual,Path(temp));self.mask=MaskAudit(archive,self.store)
        self.files=set(archive.namelist());self.checked_cards=set()
        self.cuts=load(visual/'results.json')['calibration_cutoffs']

    @lru_cache(None)
    def source(self,room,old,name,src):
        date,p,k=src
        if k<0:
            card=next(c for c in load(self.visual/'dispatch'/room/f'{old}_{old+1}.json') if c['name']==name)
            _,per_plane=self.mask.masks(room,old)
            p=card['plane'];candidates=[ids for nm,ids,_ in per_plane[p] if nm==name]
            indices=np.asarray(sorted(max(candidates,key=len)),dtype=int)
            xyz,rgb=decode_pcd(self.data.read(pcd_member(room,old,p)))
            plane=geometry.planes(one_table(self.data.read(table_member(room,old)),p))[0]
            pos=xyz[indices]
            center,actual,shape=geometry.features(pos,rgb_to_hsv(rgb[indices].astype(float)/255.),geometry.above(pos,plane))
            assert len(indices)==card['n'] and np.array_equal(actual,card['h']) and np.array_equal(shape,card['s']) and np.array_equal(center,card['xy'])
            self.checked_cards.add((room,old,name))
            return actual,shape,len(indices)
        self.plane(room,date,p)
        indices,_,hist,shape=self.store.features[room,date,p][k]
        return hist,shape,len(indices)

    @lru_cache(None)
    def plane(self,room,date,p):
        if f'{room}/scene{date}/planes/{p}/merged_plane_clouds_ds002.pcd' not in self.files:return []
        if (room,date,p) not in self.store.features:self.store._read((room,date,p))
        return self.store.features[room,date,p]

    @lru_cache(None)
    def gallery(self,room):return [c for f in sorted((self.visual/'library').glob('*.json')) if f.stem!=room for c in load(f)]

    @lru_cache(None)
    def purchased(self,room,date,paid):
        pos=[];data=[]
        for p in paid:
            local=self.plane(room,date,p)
            for j,r in enumerate(local):pos.append((p,j));data.append(r)
        if not pos:return None
        xy=np.stack([r[1] for r in data]);x=np.stack([r[2] for r in data]);sh=np.stack([r[3] for r in data])
        gallery=self.gallery(room)
        gd=np.stack([named_dist(x,sh,np.asarray(c['h']),np.asarray(c['s'])) for c in gallery],axis=1)
        return tuple(pos),x,xy,sh,gd,np.array([c['name'] for c in gallery])

    @lru_cache(None)
    def query(self,room,old,date,name,src,paid,q):
        raw=self.purchased(room,date,paid);cut=self.cuts[room]['fused'][q]
        if raw is None or cut is None:return None
        pos,x,xy,sh,gd,names=raw; z,s,n=self.source(room,old,name,src)
        shape=np.minimum(abs(np.log((sh+.02)/(s+.02)))/np.log(3),1).mean(axis=1); match=names==name
        positive=gd[:,match].min(axis=1) if match.any() else np.full(len(x),np.inf)
        negative=gd[:,~match].min(axis=1) if (~match).any() else np.full(len(x),np.inf)
        ctx=(x,xy,shape,positive,negative,cut)
        return pos,z,n,ctx,int(decision(ctx,z))

    @lru_cache(None)
    def named_surfaces(self,room,date,name):
        _,all_masks=self.mask.masks(room,date)
        return {p for p,v in all_masks.items() if any(row[0]==name for row in v)}

    @lru_cache(None)
    def score_fields(self,room,date,name,precise,support):
        all_names,raw=self.mask.masks(room,date)
        labels={}
        if precise:
            p,j=precise
            assert (room,date,p) in self.store.features
            names=self.mask.matches(room,date,p,j)
            labels['fine']='correct' if name in names else 'different_name' if names else 'unsupported'
        else:labels['fine']='open_witnessed' if name in all_names else 'open_unwitnessed'
        if support is None:labels['support']='open_witnessed' if name in all_names else 'open_unwitnessed'
        else:
            labels['support']='correct' if any(v[0]==name for v in raw.get(support,())) else 'witnessed_elsewhere' if name in all_names else 'undocumented'
        return labels


def ident(x):return OPEN if x==OPEN else tuple(x)


def cold_record(ref,prior,witness,summary,examples,key,true_planes):
    pos,z,n,ctx,full=ref
    x,xy,shape,positive,negative,cut=ctx
    kind=witness['kind'];b=0 if kind=='blocks' else int(kind)
    encoded=header(z,b)
    assert sha256(encoded).hexdigest()==witness['header_sha256'] and full==witness['full'] and n==witness['count']
    a,bound_hi=wire_bounds(encoded,x,b)
    lo=scores(bound_hi,shape,positive,negative);hi=scores(a,shape,positive,negative)
    far=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)>=.10
    opts=outer_set(lo,hi,far,cut)
    assert full in opts
    support,route=project(opts,pos,prior)
    amb=len(opts)>1
    positive_b=len(support)==1 and support[0]!=OPEN
    single_c=len(route)==1
    c=Counter(calls=1,full_signed=int(full!=OPEN),a_fixed=int(not amb),a_fixed_open=int(opts==[OPEN]),
              a_ambiguous=int(amb),b_field_fixed=int(len(support)==1),b_positive=int(positive_b),
              c_fixed=int(single_c),b_positive_while_a_ambiguous=int(amb and positive_b),
              c_fixed_while_a_ambiguous=int(amb and single_c),
              c_fixed_while_b_ambiguous=int(len(support)>1 and single_c),
              changed_route_while_a_ambiguous=int(amb and single_c and route[0]!=prior),
              retained_route_while_a_ambiguous=int(amb and single_c and route[0]==prior),
              new_support_changed_prior=int(amb and positive_b and support[0]!=prior))
    if amb and positive_b:
        observed='correct' if support[0] in true_planes else 'witnessed_elsewhere' if true_planes else 'undocumented'
        c['new_support_observed_'+observed]+=1
    for label,recipe in witness['witnesses'].items():
        alt=alternative(z,x,b,n,recipe['recipe'])
        assert header(alt,b)==encoded and sha256(alt.astype('<f8').tobytes()).hexdigest()==recipe['alt_sha256']
        if label=='native':assert np.array_equal(native(integers(alt,n)),alt)
        out=decision(ctx,alt);assert out==recipe['alternative'] and out!=full and out in opts and amb
        c[label+'_exact_difference']+=1
        if positive_b:c[label+'_ambiguous_identity_certified_support']+=1
        if single_c:c[label+'_ambiguous_identity_certified_route']+=1
        if single_c and not positive_b:c[label+'_ambiguous_support_certified_route']+=1
        if positive_b or single_c:
            eg=dict(room=key[0],old=key[1],date=key[2],name=key[3],call=key[4],prior_surface=prior,
                    full=OPEN if full==OPEN else pos[full],alternate=OPEN if out==OPEN else pos[out],
                    possible_outputs=len(opts),support_projection=support,route_projection=route,source=witness['source'],
                    first_use=witness['first_use'],target_annotated_on_surfaces=sorted(true_planes),header_sha256=witness['header_sha256'],recipe=recipe)
            category=(kind,label,('support' if positive_b else 'route'),('first_original' if witness['first_use'] and witness['source'][0]=='initial' else 'other'))
            examples.setdefault('/'.join(category),eg)
    parts=['all']
    if witness['first_use']:parts+=['first_use','first_'+witness['source'][0]]
    for part in parts:summary[part][kind].update(c)


def perf(row,dates_grade):
    u=row['updates']; action=row['route_cert']
    c=Counter(jobs=1,observations=len(u),real_calls=sum(s['real_call'] for s in u),asks=len(row['asked']))
    for f in ('support','fine'):c[f+'_'+dates_grade[f]]+=1
    fine=row['pick'] is not None;support=row['support'] is not None
    c.update(fine_signed=int(fine),support_signed=int(support),support_only=int(support and not fine),
             support_only_stopped=int(row['positive_support_stopped']),routing_known=int(action is not None),
             fallback_used=int(action is None),routing_changed=int(row['next_prior']!=row['prior']),
             routing_changed_no_fine=int(not fine and row['next_prior']!=row['prior']),
             next_appearance_same=int(row['next_src']==row['src']))
    if support and not fine:c['support_only_'+dates_grade['support']]+=1
    if u and len(u[-1]['options'])>1 and len(u[-1]['routes'])==1 and not support:c['route_only']=1
    return c


def run(args):
    outpath=args.output
    with gzip.open(args.trace,'rt') as f:runs=json.load(f)
    with gzip.open(args.witnesses,'rt') as f:wrows=json.load(f)
    w={(v['room'],v['anchor'],v['visit'],v['name'],v['call'],v['kind']):v for v in wrows}
    assert len(w)==len(wrows)==1945
    sums=defaultdict(lambda:defaultdict(Counter));cold=defaultdict(lambda:defaultdict(Counter))
    byroom=defaultdict(lambda:defaultdict(Counter)); windows=defaultdict(dict)
    audit=Counter();examples={};pairs=defaultdict(Counter)
    with ZipFile(args.archive) as a, TemporaryDirectory() as scratch:
        judge=NativeScorer(a,args.visual,scratch)
        for k,ep in sorted(runs.items()):
            q,code,mode,room,old=k.split('/');old=int(old);tag='/'.join((q,code,mode));window=Counter()
            sums['all'][tag].update(windows=1,templates=ep['templates_registered'],stored_bytes_registered=ep['retained_bytes_on_write'])
            for day in ep['dates']:
                dt=day['date'];callnum=Counter();paid=set()
                memberships=Counter()
                for step,turn in enumerate(day['rounds'],1):
                    assert not paid.intersection(turn['grants']) and set(turn['requests'].values())==set(turn['grants'])
                    paid.update(turn['grants'])
                    for name,r in day['rows'].items():
                        ev=next((y for y in r['updates'] if y['step']==step),None)
                        if ev is None:continue
                        ref=judge.query(room,old,dt,name,tuple(r['src']),tuple(sorted(paid)),q)
                        audit['actor_calls_checked']+=1;memberships['same_input_calls']+=1
                        assert ev['real_call']==(ref is not None)
                        out=OPEN if ref is None or ref[-1]==OPEN else ref[0][ref[-1]]
                        possibilities=[ident(x) for x in ev['options']]
                        ok=out in possibilities
                        memberships['same_input_full_in_set']+=int(ok)
                        if mode!='ordinary':assert ok,(k,dt,name,out,possibilities)
                        exact=out!=OPEN
                        expected_support=out[0] if exact else OPEN
                        expected_route=out[0] if exact else r['prior']
                        if mode!='ordinary':
                            assert expected_support in ev['supports'] and expected_route in ev['routes']
                        if mode=='full' and q=='0.8' and ref is not None:
                            callnum[name]+=1;wk=(room,old,dt,name,callnum[name])
                            for b in ('blocks','1','2','4','8'):
                                cold_record(ref,r['prior'],w[wk+(b,)],cold,examples,wk,judge.named_surfaces(room,dt,name))
                            audit['full_cold_calls']+=1
                assert sorted(paid)==day['opens']
                point=Counter(opens=len(paid),pcd_bytes=day['pcd_bytes'],table_bytes=day['table_bytes'])
                point.update(memberships)
                for name,r in day['rows'].items():
                    p=tuple(r['pick']) if r['pick'] is not None else None
                    hidden=judge.score_fields(room,dt,name,p,r['support'])
                    point.update(perf(r,hidden))
                    if mode in ('partial','continue'):
                        reference=runs['/'.join((q,code,'atomic',room,str(old)))]['dates'][day['lag']-1]
                        nr=reference['rows'][name]
                        diff=pairs[tag+'/'+('initial' if day['lag']==1 else 'follow')]
                        diff.update(jobs=1,different_first_request=int(r['asked'][:1]!=nr['asked'][:1]),
                            different_inherited_route=int(r['prior']!=nr['prior']),different_fine=int(r['pick']!=nr['pick']),
                            different_support=int(r['support']!=nr['support']),different_asked=int(r['asked']!=nr['asked']),
                            different_template=int(r['src']!=nr['src']))
                if mode in ('partial','continue'):
                    refd=runs['/'.join((q,code,'atomic',room,str(old)))]['dates'][day['lag']-1]
                    pairs[tag+'/'+('initial' if day['lag']==1 else 'follow')].update(
                         changed_dated_surface_set=int(refd['opens']!=day['opens']), window_dates=1)
                sums['all'][tag].update(point)
                if day['lag']>1:
                    sums['follow'][tag].update(point);byroom[room][tag].update(point);window.update(point)
            windows[tag][f'{room}/{old}']=window
        audit.update(distinct_native_pcds=len(judge.store.features),
                     native_points_measured=judge.store.unique_input_points,original_mask_count=judge.mask.native_mask_count,
                     original_old_cards_verified=len(judge.checked_cards),
                     original_mask_indices=judge.mask.native_index_count,actor_runs=len(runs),cold_witness_rows=len(wrows))
    assert audit['full_cold_calls']==389
    assert all(v['jobs']==176 for v in sums['follow'].values())
    obj=dict(audit=audit,cold=cold,performance=sums,pairs_against_atomic=pairs,followup_by_room=byroom,
             followup_by_window=windows,trace_sha256=sha256(args.trace.read_bytes()).hexdigest(),
             strict_witnesses_sha256=sha256(args.witnesses.read_bytes()).hexdigest())
    outpath.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
    args.examples.write_text(json.dumps(examples,sort_keys=True,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','visual','trace','witnesses','output','examples'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a)
