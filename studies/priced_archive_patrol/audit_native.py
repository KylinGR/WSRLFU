"""Audit elapsed positioning, sensor shutter responses, and physical time-window misses."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import json
HERE=Path(__file__).resolve().parent
def scan(split):
    files=sorted((HERE/'native'/split).glob('*/*.json'));source={};counts=Counter()
    previous={};front0={}
    def same(key,value):
        if key not in previous:previous[key]=value
        assert previous[key]==value
    for f in files:
        r=json.loads(f.read_bytes());i=r['layout'];g=r['wing'];s=r['side_delay'];a=r['route'];r0=r['root_delay'];m=r['side_path']
        key=i,g,m,r0,s,a;assert key not in source;source[key]=r
        for e in r['events']:
            if 'elapsed' not in e:continue
            t1,t2,r1,r2=e['elapsed']
            d=r0 if e['stage']=='front' else s
            assert abs((t2-t1)-d)<1.e-6
            counts['native_hold_checks']+=1
            counts['holds_during_which_the_carriage_actually_moved']+=abs(r2-r1)>.05
        for k,sha in r['nav']:
            same((i,g,k,0 if k!='side' else r0),sha)
            if k in ('initial','front'):same((i,k),sha)
        if r['receipt']:
            x={(q['cargo'],q['open']):q for q in r['receipt']}
            assert x[0,0]['sha']==x[1,0]['sha'] and all(x[c,0]['y']==-1 and not x[c,0]['eligible'] for c in (0,1))
            counts['paired_shutter_exposures']+=1
            counts['eligible_open_current_receipts']+=sum(x[c,1]['eligible'] for c in (0,1))
        counts['complete_native_job']+=bool(r['served'])
    n=6 if split=='fit' else 12
    assert len(files)==n*96
    paired=[]
    for i in range(n):
        for g in (0,1):
            old=source[i,g,True,0,0,'descend'];new=source[i,g,True,0,12,'descend']
            def data(row):
                return {'rail':row['terminal_rail'],'since_release':row['terminal_time']-row['release'] if row['terminal_time'] else None,
                        'signed_opportunity':sum(q['eligible'] for q in row['receipt'] if q['open']),'time':row['elapsed'],'photo':row['receipt'][1]['sha'] if row['receipt'] else None}
            paired.append(dict(i=i,wing=g,on_time=data(old),delayed=data(new)))
    metrics={}
    for g in (0,1):
        group=[r for r in paired if r['wing']==g]
        metrics[str(g)]={}
        for label in ('on_time','delayed'):
            subset=[r[label] for r in group]
            metrics[str(g)][label]={k:mean(s[k] for s in subset if s[k] is not None) for k in ('rail','since_release','time')}
            metrics[str(g)][label]['signed_opportunities']=sum(s['signed_opportunity'] for s in subset)
    return dict(raw_native_trajectories=len(files),counts=dict(counts),paired_descent=metrics,pairs=paired)
if __name__=='__main__':
    output={s:scan(s) for s in ('fit','test')}
    (HERE/'native_audit.json').write_text(json.dumps(output,indent=2)+'\n')
