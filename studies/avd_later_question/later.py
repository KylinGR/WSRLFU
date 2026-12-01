"""A new historical evidence request is announced after the original trained robot acts."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,gzip,json

def raw_observation(row,t):
    p=row.get('faster_rcnn_proposals');i=t-1
    if p is None or p[2][i]<=0 or p[3][i]<.5:return None
    return tuple(int(p[c][i]) for c in range(4,8))

def overlap(a,b):
    v=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    sa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);sb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return v/(sa+sb-v) if sa+sb>v else int(v>0)
def output_code(raw,kind):return bool(raw is not None) if kind=='claim' else raw
def collect(a):
    paths=json.loads(gzip.decompress(a.paths.read_bytes()));sealed=[]
    for token,part in paths.items():
        room,target=token.split('/');t=int(target);names=part['names']
        sc=json.loads((a.data/room/'annotations_new.json').read_bytes());observed={i:raw_observation(sc[n],t) for i,n in enumerate(names)}
        # No target boxes or annotations enter the choice to release an archival record.
        store={int(k):tuple(tuple(s) for s in v) for k,v in part['paths'].items()}
        groups={(j,b):ss for j,b,ss in part['membership']}
        for suite,job,i in part['official']:
            now,act,dst=store[i][0]
            if dst<0 or dst==i:continue
            hist=groups[(dst,part['present'][i])]
            if len(hist)<2:continue
            # The same present view ensures identical proposed box if both rerun policies sign.
            actions={store[j][1][2] for j in hist}
            for kind in ('claim','region'):
                archived={k:output_code(observed[k],kind) for k in hist}
                possible=set(archived.values());early=len(actions)>1
                late=not early and len(possible)>1
                full=archived[i];locked=not early and late
                earlier_only=None if locked and kind=='region' else False if locked else full
                if not early and not late:
                    assert possible=={full}
                sealed.append(dict(room=room,target=t,suite=suite,job=job,source=names[i],kind=kind,prior_grant=early,later_grant=late,
                                   full_answer=full,without_later_grant=earlier_only,full_box=observed[i],cohort=len(hist)))
    a.out.write_bytes(gzip.compress(json.dumps(sealed,sort_keys=True,separators=(',',':')).encode(),mtime=0))
def score(a):
    sealed=json.loads(gzip.decompress(a.trace.read_bytes()));totals=defaultdict(Counter);annotations={}
    for r in sealed:
        room=r['room'];name=r['source'];t=r['target']
        if room not in annotations:
            annotations[room]=json.loads((a.data/room/'annotations_new.json').read_bytes())
        gt=annotations[room][name]['bounding_boxes'];correct=r['full_box'] is not None and any(b[4]==t and overlap(r['full_box'],b[:4])>.3 for b in gt)
        for pop in ('all',room,'action_compatible' if not r['prior_grant'] else 'action_required_old'):
            c=totals[r['kind']+'/'+pop];c['jobs']+=1;c['eager_grants']+=1;c['before_new_question']+=r['prior_grant'];c['new_grants']+=r['later_grant']
            c['resolved_without_any_read']+=not(r['prior_grant'] or r['later_grant'])
            c['full_positive']+=bool(r['full_answer']);c['full_correct_positive']+=bool(r['full_answer']) and correct
            c['without_new_positive']+=bool(r['without_later_grant']);c['without_new_correct_positive']+=bool(r['without_later_grant']) and correct
            c['lost_correct_if_original_erased']+=bool(r['full_answer']) and not bool(r['without_later_grant']) and correct
    a.out.write_text(json.dumps(dict(cells=totals,trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest()),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(required=True)
    for verb,items,fn in [('collect',('data','paths','out'),collect),('score',('data','trace','out'),score)]:
        c=s.add_parser(verb);c.set_defaults(fn=fn)
        for k in items:c.add_argument(k,type=Path)
    a=p.parse_args();a.fn(a)
