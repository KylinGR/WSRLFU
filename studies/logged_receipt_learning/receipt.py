"""Project a single purchased trajectory to the only data fields permitted to the learner."""
FIELDS={'path','front','side','obs','witness','ok','p_root','p_second','seconds','whole_seconds','views','item_views'}
def visibility(q):
    if not q or not q['turned']:return -1
    a,b,n,w,v=q['f']
    return int(v>=15 if n==1 else n>=2 and w>=7 and v>=max(7,.022*w*w))
def symbol(q):
    if not q or not q['turned']:return -1
    a,b,n,w,v=q['f']
    if n==1:f,m=12,8
    elif n>=2 and w>=7:f,m=max(12,.035*w*w),max(8,.025*w*w)
    else:return -1
    return int(b>a) if max(a,b)>=f and abs(a-b)>=m else -1
def observed(row):
    q={a['kind']:a for a in row['receipts']};core=q['initial'];side=q.get('side');end=q.get('cargo')
    roots=row['call_log'];path=row['first']
    if path=='side':path='s_'+row['continuation'] if row['continuation']!='side' else 's_pass'
    wit=-1
    if end and end['turned'] and abs(end['rail'])<.10:
        positive=[k for k,v in enumerate(end['source_pixels'][:2]) if v>=20]
        if len(positive)==1:wit=positive[0]
    result=dict(path=path,front=visibility(q.get('front')),side=visibility(side) if path.startswith('s_') else -2,
                obs=symbol(end),witness=wit,ok=bool(row['completed'] and row['core']==0 and core['turned'] and core['source_pixels'][2]>=20 and abs(core['rail']-1.68)<.1),
                p_root=roots[0]['p'],p_second=next((x['p'] for x in roots if x['stage']=='side'),1.),
                seconds=round(row['time']-row['decision'],6),whole_seconds=round(row['time'],6),
                views=sum(bool(v['turned']) for v in q.values()),item_views=int(bool(end and end['turned'])))
    assert set(result)==FIELDS
    if row['executor'] in ('pass','wait','descend','s_pass','s_wait','s_descend'):
        # If gait stopped before branching, all physically unrealized direct/continuation assignments still cost their failure.
        result['path']=row['executor']
        if result['path'].startswith('s_') and not side:result['side']=-1
    return result
