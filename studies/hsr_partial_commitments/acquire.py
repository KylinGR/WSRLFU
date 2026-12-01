"""Original dated HSR purchases, semantic commitments and later routing updates."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fields import OPEN,context,make_card,outcomes,project
from run import NativeBroker,population


def replay(room,old,headers,route,classic,cut,coding,mode,service):
    # The actor receives no raw historical appearance or pointer to its archive.
    saved={c['name']:c for c in headers}
    names=sorted(saved)
    priors={n:saved[n]['source'][1] for n in names}
    assert all(set(c)=={'name','shape','source','header'} for c in headers)
    if coding!='full':assert all(len(c['header'])<77*8 for c in headers)
    writes=len(saved);storage=sum(len(c['header']) for c in saved.values())
    dates=[];partial=mode in ('partial','continue')
    for lag in (1,2,3):
        date=old+lag;day=service(room,date)
        ranks={n:sorted(route,key=lambda p:(float(np.linalg.norm(route[p]-route[priors[n]])),p)) for n in names}
        rows={n:dict(prior=priors[n],src=saved[n]['source'],asked=[],pick=None,support=None,
                     route_cert=None,updates=[],positive_support_stopped=False) for n in names}
        done=set()
        for step in range(1 if lag==1 else 2):
            req={}
            for n in names:
                if n in done:continue
                p=next((k for k in ranks[n] if k not in day.spent),None)
                if p is not None:req[n]=p;rows[n]['asked'].append(p)
            if not req:break
            day.purchase(req)
            for n in names:
                if n in done:continue
                card=saved[n];row=rows[n]
                ctx=context(day.cache,room,date,n,card['shape'],classic)
                positions=ctx.positions if ctx else ()
                opts=outcomes(ctx,cut,coding,card['header'],mode)
                supports,routes=project(opts,positions,priors[n])
                possible=lambda seq:[list(positions[i]) if i!=OPEN else OPEN for i in seq]
                row['updates'].append(dict(step=step+1,options=possible(opts),supports=list(supports),
                         routes=list(routes),real_call=bool(ctx is not None and cut is not None)))
                a=opts[0] if len(opts)==1 else None
                is_exact=a is not None and a>=0
                b=supports[0] if len(supports)==1 and supports[0]!=OPEN else None
                c=routes[0] if len(routes)==1 else None
                if not partial and not is_exact:b=None;c=(priors[n] if a==OPEN else None)
                # Latest observation can supersede a provisional coarse report if later
                # acquisitions yield a different FULL answer. No stale current B is kept.
                row['support']=b;row['route_cert']=c
                if is_exact:
                    p,k=positions[a];row['pick']=[p,k];done.add(n)
                elif mode=='partial' and b is not None:
                    row['positive_support_stopped']=True;done.add(n)
        for n,row in rows.items():
            if row['pick'] is not None:
                p,k=row['pick'];d=day.cache[p]
                saved[n]=make_card(dict(name=n,h=d['hist'][k],s=d['shape'][k]),
                                   [date,p,k],coding,mode)
                writes+=1;storage+=len(saved[n]['header'])
            rc=row['route_cert']
            if row['pick'] is not None:rc=row['pick'][0]
            if rc is not None:priors[n]=rc
            row['next_prior']=priors[n];row['next_src']=saved[n]['source']
        dates.append(dict(date=date,lag=lag,rows=rows,opens=sorted(day.spent),
                          rounds=[dict(requests=g['requests'],grants=g['grants']) for g in day.rounds],
                          pcd_bytes=sum(day.spent.values()),table_bytes=day.table_bytes))
    return dict(room=room,old=old,dates=dates,templates_registered=writes,retained_bytes_on_write=storage)


def run(work,visual,prior,out):
    broker=NativeBroker(work,visual/'current_geometry')
    ref=json.loads(gzip.decompress(prior.read_bytes()))['runs'];runs={}
    for room,old,cards,route,classic,cs in population(visual,work):
        for q,cut in cs.items():
            for coding,modes in [('full',['full'])]+[(str(b),['atomic','partial','continue','ordinary']) for b in (0,1,2,4,8)]:
                for mode in modes:
                    headers=[make_card(c,[old,int(c['plane']),OPEN],coding,mode) for c in cards]
                    ep=replay(room,old,headers,route,classic,cut,coding,mode,broker.day)
                    if coding=='full':
                        native=ref[f'{q}|scope|{room}|{old}']
                        for ours,prev in zip(ep['dates'],native['dates']):
                            assert ours['opens']==prev['opened']
                            for n,r in ours['rows'].items():
                                p=prev['rows'][n];pk=p['pick']
                                assert r['asked']==p['asked'] and r['src']==p['source'] and r['prior']==p['prior_plane']
                                assert r['pick']==([pk['plane'],pk['local']] if pk else None)
                    runs[f'{q}/{coding}/{mode}/{room}/{old}']=ep
        print(room,old,len(runs),flush=True)
    content=json.dumps(runs,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    out.write_bytes(gzip.compress(content,mtime=0))
    print('Sealed',len(runs),'policy runs;',broker.read_count,'native scans;',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','visual','prior','out'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.work,a.visual,a.prior,a.out)
