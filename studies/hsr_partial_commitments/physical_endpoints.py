"""Check which conditional alternative decisions actually differ at a physical target."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import gzip,json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from native_field_score import NativeScorer,header,alternative,decision
from fields import OPEN,wire_bounds,outer_set,project,scores
from ambiguity import outcomes
from ambiguity_wire import sorted_family,physical_family,recover


def disk(x):
    x=np.unique(np.asarray(x),axis=0);best=np.inf;center=None
    def consider(point):
        nonlocal best,center
        radius=np.linalg.norm(x-point,axis=1).max()
        if radius<best:best=radius;center=point
    for v in x:consider(v)
    for a,b in combinations(x,2):consider((a+b)/2)
    for a,b,c in combinations(x,3):
        m=np.stack((b-a,c-a))
        if abs(np.linalg.det(m))>1.e-11:
            consider(a+np.linalg.solve(2*m,(m*m).sum(axis=1)))
    return {'minimum_enclosing_radius_m':float(best),'center':center.tolist(),
            'diameter_m':float(np.linalg.norm(x[:,None]-x[None,:],axis=2).max())}


class Physical:
    def __init__(self,judge):self.j=judge

    @lru_cache(None)
    def describe(self,room,date,name,pos):
        p,k=pos;ids,center,_,_=self.j.plane(room,date,p)[k]
        ss=set(ids)
        other_names=self.j.mask.matches(room,date,p,k)
        truths=[(m,g,ct) for m,g,ct in self.j.mask.masks(room,date)[1].get(p,()) if m==name or m in other_names]
        metrics=[];all_receipts=[]
        for m,raw,ct in truths:
            hit=len(ss.intersection(raw))
            value=dict(mask_points=len(raw),intersection=hit,purity=hit/len(ss),coverage=hit/len(raw),
                       center_error_m=float(np.linalg.norm(ct-center)))
            if m==name:metrics.append(value)
            if m in other_names:all_receipts.append(dict(name=m,**value))
        return dict(surface=p,index=k,center=center.tolist(),points=len(ids),
                    matched_names=sorted(other_names),target_masks=metrics,matched_receipts=all_receipts)

    def compare(self,room,date,name,pos,i,j):
        ii=None if i==OPEN else self.describe(room,date,name,pos[i])
        jj=None if j==OPEN else self.describe(room,date,name,pos[j])
        c=Counter(pairs=1)
        if ii is None or jj is None:
            a=ii or jj
            c['sign_vs_open']=1
            lab='target' if name in a['matched_names'] else 'other_named' if a['matched_names'] else 'unmatched'
            c['sign_vs_open_'+lab]=1
            return c,dict(base=ii,alternate=jj)
        c['two_proposals']=1
        pi,pj=pos[i],pos[j];assert pi[0]==pj[0]
        di=self.j.plane(room,date,pi[0]);s1=set(di[pi[1]][0]);s2=set(di[pj[1]][0])
        d=float(np.linalg.norm(di[pi[1]][1]-di[pj[1]][1]));iou=len(s1&s2)/len(s1|s2)
        a,b=set(ii['matched_names']),set(jj['matched_names'])
        if a&b:kind='shared_named'
        elif a and b:kind='disjoint_named'
        elif a or b:kind='one_unmatched'
        else:kind='both_unmatched'
        c['two_'+kind]=1;c['separated_over_10cm']=int(d>.1);c['separated_over_20cm']=int(d>.2)
        c['both_match_requested']=int(name in (a&b));c['one_only_matches_requested']=int((name in a)!=(name in b))
        return c,dict(base=ii,alternate=jj,center_separation_m=d,proposal_jaccard=iou)


def aggregate(f,tag,v):
    for k,n in v.items():f[tag][k]=max(f[tag][k],n)


def rank(c,detail,native,first,positive):
    return (int(bool(c['two_disjoint_named']) and bool(c['one_only_matches_requested'])),
            int(bool(c['two_disjoint_named'])),int(bool(c['sign_vs_open_target'])),
            int(bool(c['separated_over_20cm'])),int(bool(c['separated_over_10cm'])),
            int(native),int(first),int(positive),detail.get('center_separation_m',0))


def analyze(args):
    reference=json.loads(gzip.decompress(args.original.read_bytes()))['runs']
    measured=json.loads(gzip.decompress(args.actor.read_bytes()))
    prepared=json.loads(gzip.decompress(args.witnesses.read_bytes()))
    ws={(v['room'],v['anchor'],v['visit'],v['name'],v['call'],v['kind']):v for v in prepared}
    fixed=defaultdict(Counter);any_scope=defaultdict(Counter);best={};physical_rows=[];coarse=[];conditional=[]
    stratumcounts=defaultdict(Counter)
    with ZipFile(args.archive) as archive,TemporaryDirectory() as tmp:
        judge=NativeScorer(archive,args.visual,tmp);pz=Physical(judge)
        for key,ep in sorted(reference.items()):
            q,rule,room,old=key.split('|');old=int(old)
            if q!='0.8' or rule!='scope':continue
            for day in ep['dates']:
                date=day['visit'];seen=set();paid=set();calls=Counter()
                for rnd in day['rounds']:
                    paid.update(rnd['grants'])
                    for name,r in sorted(day['rows'].items()):
                        if name in seen:continue
                        ref=judge.query(room,old,date,name,tuple(r['source']),tuple(sorted(paid)),q)
                        if ref is None:continue
                        pos,z,n,ctx,full=ref;x,xy,sh,gp,gn,cut=ctx
                        if full!=OPEN:seen.add(name)
                        calls[name]+=1
                        for kind in ('blocks','1','2','4','8'):
                            bits=0 if kind=='blocks' else int(kind)
                            mask=ws[room,old,date,name,calls[name],kind]
                            control=header(z,bits);ld,hd=wire_bounds(control,x,bits)
                            opts=outer_set(scores(hd,sh,gp,gn),scores(ld,sh,gp,gn),
                                           np.linalg.norm(xy[:,None]-xy[None,:],axis=2)>=.1,cut)
                            su,ro=project(opts,pos,r['prior_plane'])
                            B=len(su)==1 and su[0]!=OPEN
                            if len(opts)==1 or len(ro)!=1:continue
                            cohort='support' if B else 'route_only'
                            fixed[kind+'/'+cohort+'/all']['outer_ambiguous_calls']+=1
                            core=dict(kind=kind,room=room,old=old,date=date,name=name,call=calls[name],
                                      first=mask['first_use'],source=mask['source'],prior=r['prior_plane'],support=su,
                                      route=ro,original_index=full,options_count=len(opts),header_sha256=mask['header_sha256'])
                            if B:
                                centers=[xy[k] for k in opts];dsk=disk(centers)
                                conditional.append(dict(**core,**dsk))
                            for status,recipe in mask['witnesses'].items():
                                alt=alternative(z,x,bits,n,recipe['recipe'])
                                assert header(alt,bits)==control
                                out=decision(ctx,alt);assert out==recipe['alternative'] and out in opts
                                cc,detail=pz.compare(room,date,name,pos,full,out)
                                fixed['/'.join((kind,cohort,status))].update(cc)
                                physical_rows.append(dict(**core,status=status,recipe=recipe,adjusted_index=out,
                                                          physical=detail,classification=dict(cc)))
                            # Explore every member of the registered candidate families.
                            counts=recover(z,n);assert counts is not None
                            srt,sr=sorted_family(z,x,bits);transform,pr=physical_family(counts)
                            hits=defaultdict(Counter);tested=False
                            for arr,recipes,native_family in [(srt,sr,False),(transform,pr,True)]:
                                choices=outcomes(scores(x@arr.T,sh[:,None],gp[:,None],gn[:,None]),xy,cut)
                                found={}
                                for k in np.flatnonzero(choices!=full):
                                    a=arr[k];out=int(choices[k])
                                    digest=sha256(a.astype('<f8').tobytes()).hexdigest()
                                    if digest in found:continue
                                    found[digest]=True
                                    if header(a,bits)!=control:continue
                                    if out!=decision(ctx,a):continue
                                    assert out in opts
                                    integer=native_family or recover(a,n) is not None
                                    cc,detail=pz.compare(room,date,name,pos,full,out)
                                    for domain in (['any','integer'] if integer else ['any']):
                                        part='/'.join((kind,cohort,domain))
                                        aggregate(hits,part,cc)
                                        score=rank(cc,detail,integer,mask['first_use'],B)
                                        slot=cohort+'/'+domain
                                        if slot not in best or score>best[slot][0]:
                                            best[slot]=(score,dict(**core,status=domain,recipe=recipes[k],adjusted_index=out,
                                                alt_sha256=digest,physical=detail,classification=dict(cc)))
                                    tested=True
                            for aa,v in hits.items():any_scope[aa].update(v)
                            if tested:stratumcounts[kind][cohort]+=1
        for key,ep in measured.items():
            if not key.startswith('0.8/2/partial/'):continue
            for day in ep['dates'][1:]:
                room,date=ep['room'],day['date'];real=judge.mask.masks(room,date)
                for name,row in day['rows'].items():
                    if row['support'] is None or row['pick'] is not None:continue
                    result=row['updates'][-1];position=[tuple(v) for v in result['options']]
                    sv=row['support'];correct=[(g,c) for nm,g,c in real[1][sv] if nm==name];assert correct
                    d=[pz.describe(room,date,name,v) for v in position]
                    dsk=disk([v['center'] for v in d]);center=np.array(dsk['center'])
                    coarse.append(dict(room=room,old=ep['old'],date=date,name=name,
                       support=sv,possible_count=len(position),true_mask_points=[len(m) for m,c in correct],
                       all_candidates_match_name=all(name in c['matched_names'] for c in d),
                       some_candidate_matches_name=any(name in c['matched_names'] for c in d),
                       disk_center_distance_to_true_m=min(float(np.linalg.norm(center-x)) for m,x in correct),
                       disk=dsk,proposals=d))
    physical_summary={}
    for k in ('blocks','1','2','4','8'):
        a=[v for v in conditional if v['kind']==k]
        physical_summary[k]=dict(calls=len(a),allowed_diameter_gt10cm=sum(v['diameter_m']>.1 for v in a),
            allowed_diameter_gt20cm=sum(v['diameter_m']>.2 for v in a),
            allowed_center_radius_gt10cm=sum(v['minimum_enclosing_radius_m']>.1 for v in a))
    extra=dict(support_only_rows=len(coarse),distinct_room_date_names=len({(v['room'],v['date'],v['name']) for v in coarse}),
       every_allowed_candidate_matches=sum(v['all_candidates_match_name'] for v in coarse),
       some_allowed_candidate_matches=sum(v['some_candidate_matches_name'] for v in coarse),
       full_output_radius_le10cm=sum(v['disk']['minimum_enclosing_radius_m']<=.10 for v in coarse),
       full_output_diameter_gt10cm=sum(v['disk']['diameter_m']>.10 for v in coarse),
       full_output_diameter_gt20cm=sum(v['disk']['diameter_m']>.20 for v in coarse),
       center_within_10cm_gt=sum(v['disk_center_distance_to_true_m']<=.1 for v in coarse),
       min_target_mask_points=min(min(v['true_mask_points']) for v in coarse),max_target_mask_points=max(max(v['true_mask_points']) for v in coarse),
       min_diameter_m=min(v['disk']['diameter_m'] for v in coarse),max_diameter_m=max(v['disk']['diameter_m'] for v in coarse))
    assert len(coarse)==12
    return dict(saved_pairs_by_kind=fixed,extended_families_by_query=any_scope,
                distinct_calls_with_extended_pair=stratumcounts,cold_positive_support=physical_summary,
                longitudinal_support_only=extra),dict(saved=physical_rows,strongest={k:v for k,(_,v) in best.items()},coarse=coarse,conditional=conditional)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for item in ('archive','visual','original','actor','witnesses','results','private'):p.add_argument(item,type=Path)
    a=p.parse_args();summary,indiv=analyze(a)
    a.results.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    a.private.write_text(json.dumps(indiv,sort_keys=True,indent=2)+'\n')
