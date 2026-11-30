"""Compress each native integration once, keeping the distinctions among read, correct and supported."""
from pathlib import Path
import json
from physical import HERE
from optics import preview,decode
TAGS=('pass','wait','descend','s_pass','s_wait','s_descend')
def extract(row):
    q={x['kind']:x for x in row['receipts']}
    c=row['config'];cargo=c['cargo'];end=q.get('cargo');initial=q['initial']
    f=lambda k:int(preview(q[k]['f'])) if k in q else 0
    events={x['event']:x['time'] for x in row['events']}
    side_end=next((v for k,v in events.items() if k.startswith('second_')),row['decision'])
    return dict(i=c['i'],t=cargo,lead=int(c['lead']),name=row['executor'],front=f('front'),side=f('side'),
                obs=decode(end['f']) if end else -1, source=bool(end and end['turned'] and end['source_pixels'][cargo]>=20 and abs(end['rail'])<.10),
                ok=bool(row['completed'] and row['core']==0 and initial['turned'] and initial['source_pixels'][2]>=20 and abs(initial['rail']-1.68)<.1),
                t0=round(row['decision'],6),sw=round(side_end-row['decision'],6),time=round(row['time'],6))
def bank(split,n):
    groups={}
    for p in sorted((HERE/(split+'_raw')).glob('*/*/*/episode.json')):
        z=extract(json.loads(p.read_bytes()));k=(z['lead'],z['i'],z['t'])
        groups.setdefault(k,{})[z.pop('name')]=z
    assert len(groups)==n*4 and all(set(x)==set(TAGS) for x in groups.values())
    return [groups[k] for k in sorted(groups)]
def report_cost(r,answer,contract):
    if not r['ok'] or answer==-1:return 90
    correct=answer==r['t']
    if contract=='signed':correct=correct and r['source'] and r['obs']==answer
    return 0 if correct else 180
