"""Replay the propagation of a dated memory entry over fixed HSR surveys."""
from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import groupby
import gzip
import json
import math
import sys

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'obchange_reopened_positions'
sys.path.insert(0,str(SRC))
from extract import group_names, representative

ROOMS=('BigRoom','Kitchen','LivingArea','Office','SmallRoom')
ARMS=('gone','pending','fresh','expires','retain_all','exact_xy')
BUDGETS=(1,2,'all')


def source_index(v):
    result={}
    for target,observations in group_names(v).items():
        obs,amb=representative(observations)
        if obs is None or amb:
            result[target]=None
            continue
        result[target]=state(v,int(obs['plane']),obs)
    return result


def state(v,p,rec):
    return {'plane':p,'center':v['planes'][str(p)]['table'][:3],'xy':rec['xy'],'date':v['visit']}


def priority(v,known,arm):
    def key(s):
        center=v['planes'][s]['table'][:3]
        dist=math.dist(center,known['center'])
        if arm=='exact_xy':
            return math.dist(center[:2],known['xy']),dist,int(s)
        return dist,int(s)
    return [int(p) for p in sorted(v['planes'],key=key)]


def labels(v,p):
    observations=v['planes'][str(p)]['receipts']
    found={}
    for target in sorted({r['name'] for r in observations}):
        r,amb=representative([s for s in observations if s['name']==target])
        if r and not amb:
            found[target]=state(v,p,r)
    return found


def budget_number(cap,v):
    return len(v['planes']) if cap=='all' else min(cap,len(v['planes']))


def visit_search(v,known,tracked,arm,cap,mode,init=False):
    names=tuple(sorted(known))
    if mode=='cold':
        pools=[(s,) for s in names]
    else:
        pools=[names]
    results={};cost=Counter();global_seen=set()
    for pool in pools:
        cache={}; asked={n:[] for n in pool};hits={};methods={}
        orders={n:priority(v,known[n], 'pending' if init else arm) for n in pool}
        for _ in range(budget_number(cap,v)):
            requests={}
            for n in pool:
                if n in hits or not (init or tracked[n]):continue
                nxt=next((i for i in orders[n] if i not in cache),None)
                if nxt is not None: requests[n]=nxt
            if not requests:break
            new=set(requests.values())
            for n,p in requests.items():asked[n].append(p)
            cost['requests']+=len(requests)
            cost['bundles']+=len(new)
            cost['bytes']+=sum(v['planes'][str(i)]['bundle_bytes'] for i in new)
            global_seen.update(new)
            for i in new:
                cache[i]=labels(v,i)
            for n in pool:
                if n in hits or (not init and arm=='gone' and not tracked[n]):continue
                own=requests.get(n)
                candidates=([own] if own is not None and own in new else [])+[p for p in orders[n] if p in new and p!=own]
                for p in candidates:
                    if n in cache[p]:
                        hits[n]=cache[p][n]
                        methods[n]='own' if p==own else 'peer'
                        break
        for n in pool:
            results[n]={'asked':asked[n],'hit':hits.get(n),'how':methods.get(n),'opened':sorted(cache),
                        'active':bool(init or tracked[n])}
    return results,dict(cost),sorted(global_seen)


def episode(visits,t,h,arm,cap,mode):
    anchor,v=visits[t:t+2]; d=source_index(anchor); valid={n:x for n,x in d.items() if x}
    tracked={n:True for n in valid}
    history={n:[known] for n,known in valid.items()}
    retained_views={n:[] for n in valid}
    first,firstcost,union=visit_search(v,valid,tracked,arm,1,mode,init=True)
    target={n for n,x in first.items() if x['hit'] is None}
    pending=valid.copy()
    for n,row in first.items():
        retained_views[n].append({'date':v['visit'], 'opened':row['opened'], 'position':row['hit']})
        if row['hit']:
            pending[n]=row['hit'];history[n].append(row['hit'])
        if n in target and arm in ('gone','dormant'):
            tracked[n]=False
    traces={};costs=[firstcost];unions=[union]
    audits=[]
    for measured in visits[t+1:t+2+h]:
        by_name=defaultdict(list)
        for p in measured['planes']:
            for name in labels(measured,int(p)):
                by_name[name].append(int(p))
        audits.append({n:sorted(by_name[n]) for n in valid})
    for lag,measured in enumerate(visits[t+2:t+2+h],2):
        if arm=='fresh':
            known=valid
        elif arm in ('retain_all','exact_xy'):
            known={n:history[n][-1] for n in valid}
        else:
            known=pending
        current,newcost,union=visit_search(measured,known,tracked,arm,cap,mode)
        costs.append(newcost);unions.append(union)
        for n,reading in current.items():
            retained_views[n].append({'date':measured['visit'], 'opened':reading['opened'], 'position':reading['hit']})
            if reading['hit']:
                record=reading['hit'];history[n].append(record);pending[n]=record
                if arm=='dormant':tracked[n]=True
            elif arm in ('expires','retain_all'):
                # The dated negative expires before the next query. Positive
                # history remains available; never overwrite it with an inferred coordinate.
                pass
        traces[lag]=current
    rows=[]
    for n in sorted(valid):
        seq=[{'visit':v['visit'],'asked':first[n]['asked'],'hit_plane':first[n]['hit']['plane'] if first[n]['hit'] else None,
              'how':first[n]['how'],'initial':True,'seen_in_audit':audits[0][n]}]
        for lag,measured in enumerate(visits[t+2:t+2+h],2):
            read=traces[lag][n]
            ans='current' if read['hit'] else 'gone' if arm in ('dormant','gone') and not read['active'] else 'open'
            seq.append({'visit':measured['visit'],'asked':read['asked'],'hit_plane':read['hit']['plane'] if read['hit'] else None,
                        'how':read['how'],'answer':ans,'active_start':read['active'],'seen_in_audit':audits[lag-1][n],
                        'requested_bytes':sum(measured['planes'][str(p)]['bundle_bytes'] for p in read['asked'])})
        item={'name':n,'target':n in target,'origin_plane':valid[n]['plane'],'dates':seq}
        if arm in ('retain_all','exact_xy'):
            assert len(retained_views[n])==h+1 and history[n][0]==valid[n]
            item['archived_positive_coordinates']=history[n]
            item['archived_observation_history']=retained_views[n]
        rows.append(item)
    return {'room':anchor['room'],'anchor':anchor['visit'],'initial':v['visit'],'weak_origins':sum(x is None for x in d.values()),
            'names':rows,'costs':costs,'opened':unions}


def aggregate(episodes,earliest=None,room=None):
    out=Counter();unique=set();all_after=set();anchors=set();selected=set()
    for e in episodes:
        if room and e['room']!=room:continue
        for origin in e['names']:
            n=origin['name']; name=(e['room'],n)
            if earliest is not None and earliest[name]!=e['anchor']:continue
            out['eligible_origins']+=1
            if not origin['target']:continue
            selected.add(name);out['matched_initial_miss']+=1
            seq=origin['dates'];first_audit=bool(seq[0]['seen_in_audit'])
            out['same_date_other_surface']+=first_audit
            out['initial_exhaustively_unwitnessed']+=not first_audit
            later=seq[1:]
            out['ever_observable_later']+=any(s['seen_in_audit'] for s in later)
            out['ever_signed_later']+=any(s['answer']=='current' for s in later)
            out['initially_unwitnessed_later_observable']+=(not first_audit and any(s['seen_in_audit'] for s in later))
            out['initially_unwitnessed_later_signed']+=(not first_audit and any(s['answer']=='current' for s in later))
            out['miss_in_all_dates_including_audits']+=(not first_audit and not any(s['seen_in_audit'] for s in later))
            for lag,s in enumerate(later,1):
                truth=bool(s['seen_in_audit']);signed=s['answer']=='current'
                tag='lag'+str(lag)+'_'
                out['later_requests']+=1
                out['later_observable']+=truth;out[tag+'observable']+=truth
                out['later_reads_by_target']+=len(s['asked'])
                out['later_bytes_by_target_before_sharing']+=s['requested_bytes']
                out['later_signed']+=signed;out[tag+'signed']+=signed
                out['later_peer_signed']+=s['how']=='peer'
                out['later_passive_revival']+=(s['how']=='peer' and not s['active_start'])
                out['later_open']+=s['answer']=='open';out['later_gone_outputs']+=s['answer']=='gone'
                out['gone_refuted_at_its_own_date']+=(s['answer']=='gone' and truth)
                out['gone_unadjudicated_at_its_own_date']+=(s['answer']=='gone' and not truth)
                assert not signed or s['hit_plane'] in s['seen_in_audit']
                key=(e['room'],n,s['visit'])
                all_after.add(key)
                if signed:unique.add(key)
                anchors.add((e['room'],e['anchor'],n,s['visit']))
    out['unique_matched_room_names']=len(selected)
    out['distinct_later_room_name_dates']=len(all_after)
    out['distinct_signed_room_name_dates']=len(unique)
    return dict(out)


def pool_cost(episodes,size):
    total=Counter();union=set()
    for e in episodes:
        dates=[n['visit'] for n in e['names'][0]['dates']]
        for idx,(cost,ps,date) in enumerate(zip(e['costs'],e['opened'],dates)):
            for k,v in cost.items():total[('prefix_' if idx==0 else 'future_')+k]+=v
            union.update((e['room'],date,p) for p in ps)
    total['cross_window_unique_bundles']=len(union)
    total['cross_window_unique_bytes']=sum(size[key] for key in union)
    return dict(total)


def run():
    data=json.loads((SRC/'observations.json').read_bytes())
    visits={r:[] for r in ROOMS}
    size={}
    for v in data['visits'].values():
        visits[v['room']].append(v)
        for p,s in v['planes'].items():size[v['room'],v['visit'],int(p)]=s['bundle_bytes']
    for group in visits.values():group.sort(key=lambda row:row['visit'])
    all_origins=sum(len(source_index(v)) for g in visits.values() for v in g[:-1])
    assert all_origins==169
    results={};traces={}
    for h in (2,3):
        earliest={}
        for r,group in visits.items():
            for i in range(len(group)-h-1):
                for n,x in source_index(group[i]).items():
                    if x is not None:earliest.setdefault((r,n),group[i]['visit'])
        for mode in ('cold','shared'):
            for cap in BUDGETS:
                for arm in (*ARMS,*(['dormant'] if mode=='shared' else [])):
                    key=f'H{h}/{mode}/{cap}/{arm}'
                    episodes=[episode(group,i,h,arm,cap,mode) for group in visits.values() for i in range(len(group)-h-1)]
                    results[key]={'all':aggregate(episodes),'earliest':aggregate(episodes,earliest),
                                  'rooms':{r:aggregate(episodes,room=r) for r in ROOMS},
                                  'weak_origins':sum(e['weak_origins'] for e in episodes),'costs':pool_cost(episodes,size)}
                    traces[key]=episodes
    for h in (2,3):
        for mode in ('cold','shared'):
            for cap in BUDGETS:
                stem=f'H{h}/{mode}/{cap}/'
                assert results[stem+'pending']==results[stem+'expires']==results[stem+'retain_all']
                assert traces[stem+'pending']==traces[stem+'expires']
                for left,right in zip(traces[stem+'pending'],traces[stem+'retain_all']):
                    assert [n['dates'] for n in left['names']]==[n['dates'] for n in right['names']]
    opts=[]
    for e in traces['H2/cold/2/pending']:
        for n in e['names']:
            if n['target'] and any(s['answer']=='current' for s in n['dates'][1:]):
                opts.append((bool(n['dates'][0]['seen_in_audit']),e['room'],e['anchor'],n['name'],n))
    illustrative=min(opts) if opts else None
    result={'publisher_md5':data['md5'],'source_sha256':sha256((SRC/'observations.json').read_bytes()).hexdigest(),
            'registered_sha256':sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
            'registered_amendment_sha256':sha256((HERE/'COST_AMENDMENT.md').read_bytes()).hexdigest(),
            'all_adjacent_source_origins':all_origins,'conditions':results,'case':illustrative}
    (HERE/'results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    with (HERE/'traces.json.gz').open('wb') as dest:
        dest.write(gzip.compress(json.dumps(traces,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    print(len(results),len(traces),len(opts))


if __name__=='__main__':
    run()
