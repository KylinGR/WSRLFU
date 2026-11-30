"""Audit the saved pixels, native motions and the four compatible worlds independently of the main analysis."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import hashlib,importlib.util,json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'onboard_visual_patrol_pilot'
sp=importlib.util.spec_from_file_location('freight_rgb_audit',OLD/'audit.py')
impl=importlib.util.module_from_spec(sp);sp.loader.exec_module(impl)
FIT=json.loads((OLD/'fit.json').read_text())['threshold']
def possibilities(old,cur,target):
    worlds=[(i,j) for i,j in product(range(2),repeat=2) if (old==-1 or i==old) and (cur==-1 or j==cur)]
    reported={int(target in w) for w in worlds}
    return list(reported)[0] if len(reported)==1 else -1
def ground(p):
    if abs(p)<.1:return 1
    if abs(p-1.68)<.1:return 0
    return -1
def compare_pngs(p,q):
    a=np.asarray(Image.open(p),np.int16);b=np.asarray(Image.open(q),np.int16)
    delta=np.abs(a-b)
    return [int(np.count_nonzero(delta.max(axis=2))),int(np.max(delta))]
def main():
    counts=Counter();per=defaultdict(Counter);legs=[];failures=[];pairs={};pixel_cache={};magnitude=0.;bboxmax=0.;polarity={}
    for path in sorted((HERE/'test_raw').glob('*/*/*/*/mission.json')):
        row=json.loads(path.read_text());target=row['target'];c=row['config'];i,w=c['i'],c['world'];name=row['policy'];events=row['events'];obs=row['reads'];go=row['returned']
        try:
            signs=[];source=[]
            for q in obs:
                if q['turned']:
                    ar=np.asarray(Image.open(path.parent/(q['kind']+'.png')).convert('RGB'));digest=hashlib.sha256(ar.tobytes()).hexdigest()
                    assert digest==q['sha'],'RGB digest'
                    if digest not in pixel_cache:pixel_cache[digest]=impl.features(ar)
                    assert pixel_cache[digest]==q['feat'],'feature from pixels'
                    counts['reopened_rgb_images']+=1
                s=impl.get_sign(q['feat'],FIT);signs.append(s)
                source.append(s if s>=0 and q['turned'] and ground(q['rail_actual'])==s and q['audit_pixels_clear_occupied'][s]>=20 else -1)
            if name=='selective':pairs[i,w,target]=(path,row)
            if len(signs)<2 or not row['service']:
                tr=np.load(path.parent/'trace.npz',allow_pickle=False)['trajectory']
                assert not row['service'] and row['declared']==-1 and row['reason'] and np.all(np.diff(tr[:,0])>0),'unretained motor failure'
                counts['failed_motion_track_points']+=len(tr)
                stages=[e for e in events if e['event'].endswith('transport_start')];done=[e for e in events if e['event'].endswith('transport_end')]
                for st,en in zip(stages,done):
                    moving=tr[(tr[:,0]>st['time'])&(tr[:,0]<en['time'])&(abs(tr[:,16])>.20)]
                    assert len(moving) and st['support_feet']>=1 and en['support_feet']>=1,'incomplete mission lift travel'
                    legs.append(float(np.mean(moving[:,19]>0)));counts['failed_run_loaded_legs']+=1;counts['failed_run_moving_platform_samples']+=len(moving)
                counts['failed_run_20ms_rail_bound_points']+=row['current_stability_20ms'][2]
                ev=[e for e in events if e['event']=='onboard_decision']
                if len(signs)>=2 and ev:
                    a,b=signs[:2];q=possibilities(a,b,target)
                    planned={'selective':q==-1 and b==-1,'four_worlds':q==-1 and b==-1,'resolve_current':b==-1,'pass':False,'always':True}[name]
                    assert (not ev[0]['ok'] or planned) and go==ev[0]['ok'],'unaccounted failed route'
                per[(name,target)]['motor_failure']+=1;counts['incomplete_motor_episodes']+=1
                continue
            counts['completed_episodes']+=1
            a,b=signs[:2];pre=possibilities(a,b,target)
            expected_go=dict(selective=pre==-1 and b==-1,four_worlds=pre==-1 and b==-1 and any(possibilities(a,cur,target)!=-1 for cur in (0,1)),resolve_current=b==-1,always=True,**{'pass':False})[name]
            assert expected_go==go,'route choice'
            ev=[e for e in events if e['event']=='onboard_decision'];assert len(ev)==1 and ev[0]['ok']==go and ev[0]['time']>=obs[1]['time'],'decision order'
            assert ([q['kind'] for q in obs]==(['historical','balcony','dock_return'] if go else ['historical','balcony'])),'purchased sequence'
            later=signs[1:];ss=set(x for x in later if x>=0);cur=ss.pop() if len(ss)==1 else -1
            assert [a,cur]==row['final_memory'] and possibilities(a,cur,target)==row['declared'],'query answer'
            known=set(x for x in source[1:] if x>=0);k=next(iter(known)) if len(known)==1 and cur in known else -1
            lo,hi,n=row['current_stability_20ms'];new=ground(obs[1]['rail_actual']);old=ground(obs[0]['rail_actual'])
            assert n==round((row['elapsed']-obs[1]['time'])/.02)+1,'full-step stability coverage'
            assert old==w//2 and new==w%2 and ground(lo)==ground(hi)==ground(row['rail_final'])==new,'actual assigned endpoint'
            tr=np.load(path.parent/'trace.npz',allow_pickle=False)['trajectory']
            assert tr.shape[1]==24 and np.all(np.isfinite(tr)) and np.all(np.diff(tr[:,0])>0),'native sampling'
            after=tr[tr[:,0]>=obs[1]['time']+.101,-2].astype(float)
            assert np.all(np.abs(after-(0 if new else 1.68))<.1),'sampled endpoint'
            magnitude=max(magnitude,max(abs(lo-(0 if new else 1.68)),abs(hi-(0 if new else 1.68))))
            starts=[e for e in events if e['event'].endswith('transport_start')];ends=[e for e in events if e['event'].endswith('transport_end')]
            assert len(starts)==len(ends)==(3 if go else 1),'motor ride count'
            for j,(st,en) in enumerate(zip(starts,ends)):
                moving=tr[(tr[:,0]>st['time'])&(tr[:,0]<en['time'])&(np.abs(tr[:,16])>.20)]
                assert len(moving)>0 and st['support_feet']>=1 and en['support_feet']>=1,'loaded platform'
                legs.append(float(np.mean(moving[:,19]>0)));counts['moving_platform_samples']+=len(moving)
                dz=en['pose'][2]-st['pose'][2];assert abs(dz)>.85*c['height'] and ((dz<0)==(go and j==1)),'elevation direction'
            counts['audited_lift_legs']+=len(starts);counts['motion_track_points']+=len(tr);counts['20ms_rail_bound_points']+=n
            pred=row['declared'];truth=int(target in [old,new]);aud=possibilities(source[0],k,target)
            out=('unknown' if pred<0 else 'wrong' if pred!=truth else 'true_unsupported' if pred!=aud else 'supported')
            per[name,target][out]+=1
            counts['matched_policy_reads_and_decisions']+=1
            if name=='selective':
                pairs[i,w,target]=(path,row)
                if target==old and cur<0 and not go and out=='supported':counts['historical_witness_current_unresolved_no_return']+=1
        except Exception as e:
            failures.append([str(path.relative_to(HERE)),type(e).__name__,str(e)])
    mainresult=json.loads((HERE/'results.json').read_text());condition=Counter();differences=[]
    for (i,w,t),(p,r) in pairs.items():
        if t:continue
        q,s=pairs[i,w,1]
        if min(len(r['reads']),len(s['reads']))<2 or not all(q['turned'] for rr in (r,s) for q in rr['reads'][:2]):
            condition['incomplete_two_query_prefixes']+=1;continue
        eq=[a['sha']==b['sha'] for a,b in zip(r['reads'][:2],s['reads'][:2])]
        condition['worlds']+=1;condition['pixel_identical_two_query_prefixes']+=int(all(eq))
        condition['same_rgb_features_in_two_queries']+=int([b['feat'] for b in r['reads'][:2]]==[b['feat'] for b in s['reads'][:2]])
        condition['two_query_route_changes']+=int(r['returned']!=s['returned'])
        if not all(eq):
            for j,same in enumerate(eq):
                if not same:
                    typ=['historical','balcony'][j];differences.append([i,w,typ,*compare_pngs(p.parent/(typ+'.png'),q.parent/(typ+'.png'))])
    for (name,t),c in per.items():
        ref=mainresult['policy'][name][str(t)]['counts']
        for k in ('supported','unknown','wrong','true_unsupported','motor_failure'):
            if ref.get(k,0)!=c.get(k,0):failures.append([name,t,k,ref.get(k,0),c.get(k,0)])
    result=dict(checks=dict(counts),unique_images_recomputed=len(pixel_cache),polarity_intervention=dict(condition),pixel_discrepancies=[dict(layout=i,world=w,frame=k,different_pixels=n,max_channel_difference=m) for i,w,k,n,m in differences],
                minimum_fraction_of_moving_samples_with_foot_support=min(legs,default=None),largest_post_dispatch_endpoint_deviation_m=magnitude,
                outcomes={f'{k[0]}_{k[1]}':dict(v) for k,v in per.items()},failures=failures)
    (HERE/'audit.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    if failures:raise RuntimeError(f'{len(failures)} native audit failures; see audit.json')
if __name__=='__main__':main()
