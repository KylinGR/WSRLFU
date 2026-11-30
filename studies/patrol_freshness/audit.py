"""Read raw optics and trajectories independently; no policy or simulator imports."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import numpy as np

H=Path(__file__).resolve().parent
W=list(product((0,1),repeat=2))
Q=('A','B','any','both')
P=('keep_old','overwrite','always_refresh','any_change','dependency_change','selective','enumerated','defer')

def value(w,q):
    return {'A':w[0],'B':w[1],'any':int(any(w)),'both':int(all(w))}[q]
def resolve(worlds,q):
    ans={value(w,q) for w in worlds}
    return next(iter(ans)) if len(ans)==1 else -1
def compatible(w,obs):
    return all(b<0 or w[j]==b for j,b in enumerate(obs))
def current(old,flags,late):
    return [w for w in W if compatible(w,late) and any(compatible(p,old) and all(
        flags[j]!=0 or p[j]==w[j] for j in (0,1)) for p in W)]
def decision(policy,q,old,flags,worlds):
    req=(0,) if q=='A' else (1,) if q=='B' else (0,1)
    if policy in ('keep_old','defer'):return False
    if policy in ('always_refresh','overwrite'):return True
    if policy=='any_change':return flags!=(0,0) or resolve([w for w in W if compatible(w,old)],q)<0
    if policy=='dependency_change':return any(len({w[j] for w in worlds})>1 for j in req)
    return resolve(worlds,q)<0

def recover(records,h,cnt):
    if not records:return (-1,-1)
    assert len(records)==1
    rec=records[0]; frames=rec['frames']; obs=[]
    for frame in frames:
        bits=[]
        for channel,raw in enumerate(frame['receipts']):
            s=frame['side']; sign=1 if s==0 else -1
            o=np.array(raw['origin']);d=np.array(raw['direction']);t=(sign*1.48-o[1])/d[1]
            c=o+t*d
            covered=t>0 and abs(c[0]-(-1.08 if s==0 else 3.02))<=.55-1e-6 and abs(c[2]-h*s-(.32,.58)[channel])<=.045-1e-6
            y=sign*(o[1]+raw['distance']*d[1]) if raw['distance']>=0 else -100
            b=1 if covered and abs(y-1.48)<.025 else 0 if covered and abs(y-1.90)<.025 else -1
            assert b==raw['bit'] and bool(covered)==raw['gauge_coverage']
            if b==1:assert raw['hit_geom']==f'panel_{s*2+channel}'
            if b==0:assert raw['hit_geom']==f'back_{s}'
            cnt['raw_rays']+=1;bits.append(b)
        if not frame['turned']:bits=[-1,-1]
        assert bits==frame['bits'];obs.append(bits)
    if rec['turned']:assert frames[1]['time']-frames[0]['time']>=.359
    vals=tuple(a if a==b and a in (0,1) else -1 for a,b in zip(*obs))
    assert list(vals)==rec['bits']
    cnt['two_frame_channel_receipts']+=2;cnt['unread_channels']+=vals.count(-1)
    return vals

def main():
    t=Counter(); slots=Counter(); acc={p:Counter() for p in P}
    hashes={};examples={};loads=[];doors=[];errors=[]
    for path in sorted((H/'test_raw').glob('*.json')):
        e=json.loads(path.read_bytes()); c=e['config']; h=c['height']; rows=e['rows']
        ids={f:i for i,f in enumerate(e['trace_fields'])}
        fact=lambda x:tuple((x>>j)&1 for j in (0,1))
        tr_old,mask=fact(c['old']),fact(c['touch'])
        tr_new=fact((c['command']&c['touch'])|(c['old']&~c['touch']))
        slots[c['old'],c['touch'],c['command']]+=1
        for p in (path,path.with_suffix('.npz')):hashes[p.name]=sha256(p.read_bytes()).hexdigest()
        recovered={}
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as traces:
            for name,r in rows.items():
                t['native_missions']+=1;t['motion_failure']+=not r['service']
                t['failed_dispatch']+=not r['dispatch']
                tr=traces[name]; times=tr[:,0]
                bs=tuple(recover(r[k],h,t) for k in ('old','flags','fresh'));recovered[name]=bs
                assert all(compatible(truth,obs) for truth,obs in zip((tr_old,mask,tr_new),bs))
                fac=r['facility']
                if r['dispatch']:
                    assert r['old'][0]['time']<fac['started']<fac['completed']<r['flags'][0]['time']
                    assert fac['completed']-fac['started']>=.8-1e-6
                    assert not r['fresh'] or r['flags'][0]['time']<r['fresh'][0]['time']
                    assert np.all(np.diff(tr[:,ids['facility_intervention_fraction']])>=-1e-7)
                    for j,b in enumerate((*tr_new,*mask)):
                        exp=(1 if j<2 else -1)*(1.55 if b else 2.4)
                        assert abs(fac['final_y'][j]-exp)<1e-6 and abs(tr[-1,-4+j]-exp)<1e-6
                for a in r['events']:
                    if not a['event'].endswith('_transport_start'):continue
                    b=next(z for z in r['events'] if z['time']>a['time'] and z['event'].endswith('_transport_end'))
                    leg=tr[(times>a['time']+.05)&(times<b['time']-.05)]
                    assert len(leg)>5
                    t['completed_lift_legs']+=1;t['inride_samples']+=len(leg)
                    t['samples_foot_on_car']+=int((leg[:,ids['feet_on_platform']]>0).sum())
                    loads.append(float(leg[:,ids['normal_load_N']].mean()))
                    doors.append(float(abs(leg[:,[ids['door_low_open'],ids['door_high_open']]]).max()))
                    errors.append(abs(abs(b['lift']-a['lift'])-h))
            o,g,_=recovered['pass']; prior=[w for w in W if compatible(w,o)]
            states=current(o,g,(-1,-1))
            for p in ('selective','dependency_change'):
                r=rows[p]; k='return' if r['dispatch'] and decision(p,c['active_query'],o,g,states) else 'pass'
                assert np.array_equal(traces[p],traces[k])
                assert all(r[x]==rows[k][x] for x in ('events','old','flags','fresh','elapsed','service','returning'))
                t['live_trajectories_and_receipts_exact']+=1
            at=next(v['time'] for v in rows['pass']['events'] if v['event']=='dispatch')
            a=traces['pass'];b=traces['return'];left=a[a[:,0]<=at]
            assert np.array_equal(left,b[b[:,0]<=at]);t['branch_prefix_samples_equal']+=len(left)
            for q in Q:
                for p in P:
                    take=rows['pass']['dispatch'] and decision(p,q,o,g,states)
                    k='return' if take else 'pass';r=rows[k]
                    possible=current(o,g,recovered[k][2])
                    hist=resolve(prior,q);now=hist if p=='keep_old' else resolve(possible,q)
                    if p=='overwrite':hist=now
                    if not r['dispatch']:hist=now=-1
                    sut=acc[p];sut['complete']+=r['service'] and (hist,now)==(value(tr_old,q),value(tr_new,q))
                    sut['wrong_then']+=hist not in (-1,value(tr_old,q));sut['wrong_now']+=now not in (-1,value(tr_new,q))
                    sut['unknown_then']+=hist==-1;sut['unknown_now']+=now==-1;sut['seconds']+=r['elapsed']
                    sut['unsupported_now']+=now!=-1 and any(value(w,q)!=now for w in possible)
                    sut['bought_return']+=take;t['independent_policy_workorders']+=1
                key='predicate_retained' if q=='any' and resolve(states,q)>=0 and g!=(0,0) else 'changed_read' if q=='A' and value(tr_old,q)!=value(tr_new,q) else None
                if key and key not in examples:
                    examples[key]=dict(layout=c['i'],query=q,old=o,upper_latch=g,late=recovered['return'][2],
                         old_time=rows['pass']['old'][0]['time'],latch_time=rows['pass']['flags'][0]['time'],
                         direct_seconds=rows['pass']['elapsed'],return_seconds=rows['return']['elapsed'],possible=states)
    assert len(slots)==64 and set(slots.values())=={2} and min(loads)>80 and max(doors)<.025
    ref=json.loads((H/'results.json').read_bytes())['policies']
    for p,s in acc.items():
        for k,v in s.items():assert abs(ref[p][k]-v/512)<1e-8,(p,k)
    out=dict(counts=t,computed=acc,examples=examples,min_leg_mean_foot_load_N=min(loads),max_closed_gate_m=max(doors),
             max_lift_displacement_error_m=max(errors),factorial_cells=64,replicates_per_cell=2)
    for name,data in [('audit',out),('physical_hashes',hashes)]:
        (H/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps(t))
if __name__=='__main__':main()
