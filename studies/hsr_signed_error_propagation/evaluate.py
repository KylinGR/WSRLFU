"""Join sealed motor decisions to original author's annotated point indices."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'hsr_closed_loop_reader'))
from audit_independent import GrantStore, MaskAudit


def image_id(row):
    p = row['pick']
    return None if p is None else (p['plane'],p['local'])


class Source:
    def __init__(self, archive, visual, scratch):
        self.store = GrantStore(archive, visual, scratch)
        self.truth = MaskAudit(archive,self.store)
        self.visual=visual
        self.archive=archive

    @lru_cache(None)
    def details(self,room,date, name, candidate):
        names, labels = self.truth.masks(room,date)
        locations = sorted(p for p,labels_p in labels.items() if any(n == name for n,_,_ in labels_p))
        out=dict(room=room,visit=date,target=name,documented_surfaces=locations, candidate=candidate)
        if candidate is None:
            return {**out,'grade':'open_witnessed' if name in names else 'open_unwitnessed'}
        plane, idx = candidate
        key = room,date,plane
        if key not in self.store.features:
            self.store._read(key)
        ids, center, _, _ = self.store.features[key][idx]
        points=set(ids.tolist())
        overlaps = []
        for n,truth,xy in labels.get(plane,[]):
            overlap = len(points & truth)
            if overlap == 0:
                continue
            distance = math.dist(center,xy)
            overlaps.append(dict(name=n,intersection=overlap,source_size=len(truth),distance_m=distance,
                                matches=distance <= .10 and 2*overlap>=len(points) and 10*overlap>=len(truth)))
        matched=sorted({v['name'] for v in overlaps if v['matches']})
        assert matched == sorted(self.truth.matches(room,date,plane,idx))
        return {**out,'support_grade':'correct' if plane in locations else 'witnessed_elsewhere' if locations else 'undocumented','grade':'correct' if name in matched else 'wrong' if matched else 'unsupported','matches':matched,
                'center':center.tolist(),'candidate_points':len(points),'overlaps':overlaps,'pcd_sha256':self.store.meta[key]['pcd_sha256']}

    @lru_cache(None)
    def initial(self,room,old,n):
        meta=json.loads((self.visual/'dispatch'/room/f'{old}_{old+1}.json').read_bytes())
        card=next(record for record in meta if record['name']==n)
        p=card['plane'];_,labels=self.truth.masks(room,old)
        matches=[(len(ids),xy) for nm,ids,xy in labels[p] if nm==n and len(ids)==card['n'] and math.dist(xy,card['xy']) < 1e-9]
        assert len(matches)==1,(room,old,n)
        from audit_independent import pcd_member
        return dict(visit=old,plane=p,indices=card['n'],center=card['xy'],
                    pcd_sha256=hashlib.sha256(self.archive.read(pcd_member(room,old,p))).hexdigest())

    def row(self,room,n,day):
        return self.details(room,day['visit'],n,image_id(day['rows'][n]))

    def pair(self,room,n,day,alt):
        d1,d2=self.row(room,n,day),self.row(room,n,alt)
        row=day['rows'][n];other=alt['rows'][n]
        return dict(visit=day['visit'],before=d1,after=d2,prior=[row['prior_plane'],other['prior_plane']],
                    asked=[row['asked'],other['asked']],opened=[day['opened'],alt['opened']],
                    bytes=[day['pcd_bytes'],alt['pcd_bytes']],changed=image_id(row)!=image_id(other),
                    same_grade=d1['grade']==d2['grade'])


def counts(items):
    return dict(sorted(Counter(items).items()))


def summarize(pairs):
    result={}
    for source_grade in ('*','correct','wrong','unsupported'):
        take=[r for r in pairs if source_grade=='*' or r['original']['grade']==source_grade]
        out=dict(eligible=len(take),distinct_physical_target_dates=len({(r['room'],r['original']['visit'],r['target']) for r in take}),
                 distinct_windows=len({(r['room'],r['anchor']) for r in take}),distinct_rooms=len({r['room'] for r in take}))
        for arm in ('without','appearance','route'):
            changes=Counter(); trans=Counter(); later=Counter();peer=Counter(); routing=Counter()
            for r in take:
                p=r[arm][0];b,a=p['before']['grade'],p['after']['grade']
                trans[f'{b} -> {a}']+=1
                changes.update(dict(report=p['changed'],grade=b!=a,first=p['asked'][0][:1]!=p['asked'][1][:1],
                                    grants=p['opened'][0]!=p['opened'][1],increase_reads=len(p['opened'][1])>len(p['opened'][0]),
                                    decrease_reads=len(p['opened'][1])<len(p['opened'][0]),
                                    net_reads=len(p['opened'][1])-len(p['opened'][0]),
                                    pcd_byte_delta=p['bytes'][1]-p['bytes'][0]))
                if p['asked'][0][:1]!=p['asked'][1][:1]:
                    documented=p['before']['documented_surfaces']
                    if not documented: routing['target_undocumented']+=1
                    else:
                        def label(asked):
                            return 'documented_surface' if asked and asked[0] in documented else 'other_surface'
                        routing[f"{label(p['asked'][0])} -> {label(p['asked'][1])}"]+=1
                if len(r[arm])==2:
                    t=r[arm][1];later[f"{t['before']['grade']} -> {t['after']['grade']}"]+=1
                for k,v in r[f'peers_{arm}'].items():peer[k]+=v
            out[arm]=dict(next=changes,transitions=trans,second_date=later,other_jobs=peer,changed_first_vs_original_mask=routing)
        result[source_grade]=out
    return result


def evaluate(args):
    def read(p):return json.loads(gzip.decompress(p.read_bytes()))
    orig=read(args.original); replay=read(args.gates)
    canonical = json.loads((HERE.parent/'hsr_learned_patrol/verification.json').read_bytes())['trace_sha256']
    assert hashlib.sha256(args.original.read_bytes()).hexdigest()==canonical
    with TemporaryDirectory() as tmp, ZipFile(args.archive) as archive:
        native=Source(archive,args.visual,Path(tmp));cohort=[]
        for case in orig['variants']:
            key=case['baseline'];n,lag=case['skip'];ref=orig['runs'][key]['episode'];alt=case['episode']
            room,old=ref['room'],ref['old'];day=ref['dates'][lag-1]
            x=day['rows'][n];y=alt['dates'][lag-1]['rows'][n]
            assert x['wrote'] and not y['wrote'] and x['pick']==y['pick'] and x['route_source']==y['route_source'] and x['source']==y['source']
            assert ref['dates'][:lag-1]==alt['dates'][:lag-1] and day['rounds']==alt['dates'][lag-1]['rounds']
            split=next(g for g in replay['splits'][key] if g['skip']==case['skip'])
            row=dict(room=room,anchor=old,lag=lag,target=n,original=native.row(room,n,day),
                     prior_source=x['source'],prior_priority=x['prior_plane'],how=x['how'],
                     initial=native.initial(room,old,n),original_grants=day['rounds'],
                     preceding=native.details(room,x['source'][0],n,tuple(x['source'][1:])) if x['source'][2]>=0 else None)
            for arm,run in [('without',alt),('route',split['route']),('appearance',split['appearance'])]:
                pairs=[];peer=Counter()
                for offset,(d,e) in enumerate(zip(ref['dates'][lag:],run['dates'][lag:]),1):
                    pairs.append(native.pair(room,n,d,e))
                    for other in d['rows'].keys()-{n}:
                        v=native.pair(room,other,d,e)
                        if v['changed']:
                            transition=f"{v['before']['grade']} -> {v['after']['grade']}"
                            peer[f'date_{offset}: {transition}']+=1
                row[arm]=pairs;row[f'peers_{arm}']=peer
            cohort.append(row)
        policy={}
        for mode in sorted(next(iter(replay['gates'].values()))):
            totals=Counter();origin=Counter();after=Counter();unique=defaultdict(set);rooms=defaultdict(Counter)
            transitions=Counter();covered=Counter();old_conflict=Counter();components=Counter(); changed_dates=defaultdict(set)
            for key,arms in replay['gates'].items():
                run=arms[mode];base=arms['always'];room=run['room']
                for idx,(day,ref) in enumerate(zip(run['dates'],base['dates'])):
                    if idx:
                        totals['followup_dates']+=1;totals['scans']+=len(day['opened']);totals['pcd_bytes']+=day['pcd_bytes']
                        totals['date_grants_changed']+=day['opened']!=ref['opened']
                    for n,row in day['rows'].items():
                        qty=native.row(room,n,day); grade=qty['grade']
                        if idx:
                            after[grade]+=1;rooms[room][grade]+=1
                            previous=native.row(room,n,ref)['grade']
                            transitions[f'{previous} -> {grade}']+=1
                            if previous != grade:changed_dates[f'{previous} -> {grade}'].add((room,day['visit'],n))
                            totals['followup_jobs']+=1;totals['followup_first_changed']+=row['asked'][:1]!=ref['rows'][n]['asked'][:1]
                            totals['followup_picks_changed']+=image_id(row)!=image_id(ref['rows'][n])
                        if idx<2 and row['pick'] is not None:
                            action='retained' if row['wrote'] else 'deferred'
                            for field in ('source','route_source'):
                                status='retained' if row[f'next_{field}']!=row[field] else 'deferred'
                                components[f'{field} {grade} {status}']+=1
                            origin[f'{grade} {action}']+=1
                            unique[f'{grade} {action}'].add((room,day['visit'],n))
                            if row['prior_plane']!=row['pick']['plane']:old_conflict[f'{grade} {action}']+=1
                        if idx<2:covered[grade]+=1
            policy[mode]=dict(totals=totals,eligible_write_grades=origin,eligible_distinct_physical_dates={k:len(v) for k,v in unique.items()},
                              signed_on_different_support=old_conflict,all_eligible_job_grades=covered,followup=after,
                              followup_vs_always=transitions,followup_by_room=rooms,components=components,distinct_changed_dates={k:len(v) for k,v in changed_dates.items()})
        stats=dict(verified_native_surfaces=len(native.store.features),decoded_points=native.store.unique_input_points,
                   reproduced_candidates=native.store.unique_candidates,source_masks=native.truth.native_mask_count,
                   source_mask_indices=native.truth.native_index_count)
    report=dict(protocol=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),original=canonical,
                gate_trace=hashlib.sha256(args.gates.read_bytes()).hexdigest(),single_writes=summarize(cohort),gate_policies=policy,source=stats)
    assert len(cohort)==63
    for p in policy.values():assert p['totals']['followup_jobs']==176
    for k,v in [('report',6),('first',17),('grants',7)]:assert report['single_writes']['*']['without']['next'][k]==v
    args.results.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    args.cases.write_text(json.dumps(cohort,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','gates','archive','visual','results','cases'):
        p.add_argument(name,type=Path)
    evaluate(p.parse_args())
