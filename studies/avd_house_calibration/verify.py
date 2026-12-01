"""Independent source-level witness recovery, full-route replay and wrong-cue fork validation."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from study import listed,read,save,Gallery
from check_witness import alternate,packet

def unpack(p):return json.loads(gzip.decompress(p.read_bytes()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def intersect(a,b):
    wx=min(a[2],b[2])-max(a[0],b[0]);hy=min(a[3],b[3])-max(a[1],b[1])
    if wx<=0 or hy<=0:return 0.
    inter=wx*hy;return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def check(work,source,out,result,dest,branch_result=None):
    data=read(result);cov=unpack(out/'consumer.json.gz');actor=unpack(out/'actors.json.gz');g=Gallery(work);jobs=listed(work)
    rooms={s:read(source/'source_members'/(s+'.json')) for s in {q[0] for q in jobs}}
    for p,actual in data['source_hashes'].items():assert actual==sha(out/p)
    spec=cov['witnesses'];count=Counter();example={};distinct_locations=set()
    @lru_cache(maxsize=4000)
    def alternative(feat,k,sign):
        v=g.vectors.get(k);x=g.vectors.get(feat);y=alternate(v,x,4,sign)
        assert packet(y,4)[0]==packet(v,4)[0]
        return y,hashlib.sha256(y.tobytes()).hexdigest()
    for digest,e in spec.items():
        assert hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()==digest
        s=e['scene'];frame=e['current'];obj=e['target'];feat=e['feature'];x=g.vectors.get(feat)
        native=rooms[s][frame]['faster_rcnn_proposals'];coords=[native[k][obj-1] for k in (4,5,6,7)]
        assert feat.endswith(frame[:-4]+'_'+''.join(map(str,map(int,coords)))+'.npy')
        assert native[3][obj-1]==e['current_proposal_confidence']
        refs=g.keys(obj);y=[g.vectors.get(k) for k in refs];original=list(y)
        for j,h in e['changed']:
            assert j not in e['locked']
            y[j],checksum=alternative(feat,refs[j],1 if e['alternative_score']>e['original_score'] else -1)
            assert checksum==h and not np.array_equal(y[j],original[j]);count['reconstructed_template_changes']+=1
        def score(rows):return .5*(native[3][obj-1]+max(float(np.clip(np.dot(x,w),-1,1)) for w in rows))
        a,b=score(original),score(y);assert a==e['original_score'] and b==e['alternative_score']
        assert min(a,b)<e['tracking_cutoff']<=max(a,b)<e['report_cutoff']
        count['distinct_reconstructed_witness_specs']+=1
    order=['rotate_cw','rotate_ccw','forward','backward']
    def select(native,vis,pref):
        priorities=list(dict.fromkeys([pref]+order))
        legal=[(vis[native[a]],rank,native[a]) for rank,a in enumerate(priorities) if native[a]]
        return min(legal)[2] if legal else 'OPEN'
    @lru_cache(maxsize=20000)
    def observation(s,frame,obj):
        n=rooms[s][frame];raw=n.get('faster_rcnn_proposals');bb=[raw[k][obj-1] for k in (4,5,6,7)] if raw else None
        if bb is None or min(bb)<0 or bb[2]<=bb[0] or bb[3]<=bb[1]:return None,None,False
        key=f"ActiveVisionDataset/{s}/cropped_object_proposals_faster_rcnn_bottlenecks/0/{frame[:-4]}_"+''.join(str(int(c)) for c in bb)+'.npy'
        corr=any(obj==m[4] and intersect(bb,m[:4])>.3 for m in n['bounding_boxes'])
        if not (work/'features'/key).exists() or not g.keys(obj):return bb,None,corr
        vals=[float(np.clip(np.dot(g.vectors.get(key),g.vectors.get(k)),-1,1)) for k in g.keys(obj)]
        return bb,.5*(raw[3][obj-1]+max(vals)),corr
    for op in ('f1','p80'):
        sig=data['fit']['fusion'][op];tr=data['fit']['fusion']['track']
        forkcount=Counter()
        for idx,(s,_,obj,start) in enumerate(jobs):
            for method in ('full/cold','second'):
                events=(actor[op+'/'+method][idx]['events'] if method=='full/cold' else actor[op+'/'+method][idx])
                vis=Counter();frame=start;first=None;forks=[]
                for step,(fr,action,signed) in enumerate(events):
                    assert frame==fr;vis[fr]+=1;n=rooms[s][fr]
                    bb,value,correct=observation(s,fr,obj)
                    ex=select(n,vis,'forward') if step<12 else 'OPEN'
                    center=(bb[0]+bb[2])*.5 if bb is not None else 960
                    pr='rotate_cw' if center>1280 else ('rotate_ccw' if center<640 else 'forward')
                    fo=select(n,vis,pr) if step<12 else 'OPEN'
                    if value is not None and value>=sig:
                        if method=='second' and first is None:first=fr
                        expect=fo if method=='second' and fr==first else 'REPORT'
                    elif value is not None and value>=tr:
                        expect=fo
                        if method=='full/cold' and fo!=ex and fo!='OPEN' and ex!='OPEN':
                            forks.append(dict(frame=fr,step=step,track_next=fo,explore_next=ex,score=value))
                            f=observation(s,fo,obj)[2];e=observation(s,ex,obj)[2]
                            benefit='both' if f and e else ('track_only' if f else ('search_only' if e else 'neither'))
                            forkcount['track_fork/'+('correct' if correct else 'wrong')+'/'+benefit]+=1
                    else:expect=ex
                    assert action==expect and (signed==bb if expect=='REPORT' else signed is None)
                    frame=expect;count['native_step_matches']+=1
                if method=='full/cold':assert forks==actor[op+'/forks'][idx]
            for cache in ('cold','shared'):
                rec=cov['streams'][f'{op}/{cache}/action'][idx]
                for step,fr,nxt,key in rec['ambiguous']:
                    assert actor[op+'/full/cold'][idx]['events'][step][:2]==[fr,nxt]
                    if key:
                        e=spec[key];assert e['current']==fr and e['scene']==s and e['target']==obj
                        count['audited_witnessed_move_occurrences']+=1;distinct_locations.add((s,fr,obj))
            tier=cov['streams'][op+'/cold/tier'][idx];act=cov['streams'][op+'/cold/action'][idx]
            if act['bytes']>tier['bytes'] and op not in example:
                example[op]=dict(catalog_index=idx,home=s,obj=obj,target_name=jobs[idx][1],start=start,
                                action_bytes=act['bytes'],tier_bytes=tier['bytes'],action_fine=act['fine'],tier_fine=tier['fine'])
        for k,v in forkcount.items():assert v==data['operating_points'][op+'/cold']['all'][k]
    if branch_result is not None:
        branch=read(branch_result);alternatives=unpack(out/'branch_actions.json.gz')
        assert branch['alternate_actions_sha256']==sha(out/'branch_actions.json.gz')
        for op in ('f1','p80'):
            sig=data['fit']['fusion'][op];tr=data['fit']['fusion']['track'];moves=Counter()
            for idx,(s,name,obj,start) in enumerate(jobs):
                base=actor[op+'/full/cold'][idx]['events'];forks=actor[op+'/forks'][idx]
                def end(trace):
                    fr,act,bb=trace[-1]
                    return 'open' if act=='OPEN' else ('correct' if observation(s,fr,obj)[2] else 'wrong')
                for f,alt in zip(forks,alternatives[op][idx]):
                    at=f['step'];vis=Counter()
                    assert alt[:at]==base[:at] and alt[at]==[base[at][0],f['explore_next'],None]
                    for step,(fr,act,bb) in enumerate(alt):
                        vis[fr]+=1
                        if step<=at:continue
                        native=rooms[s][fr];bbox,value,correct=observation(s,fr,obj)
                        if value is not None and value>=sig:want='REPORT'
                        elif step==12:want='OPEN'
                        else:
                            center=(bbox[0]+bbox[2])*.5 if bbox is not None else 960
                            pref='rotate_cw' if center>1280 else ('rotate_ccw' if center<640 else 'forward')
                            want=select(native,vis,pref if value is not None and value>=tr else 'forward')
                        assert want==act and (bb==bbox if want=='REPORT' else bb is None)
                        count['counterfactual_suffix_native_step_matches']+=1
                    moves[end(base)+'_to_'+end(alt)]+=1
                    count['counterfactual_single_branch_routes_independently_checked']+=1
            assert dict(moves)==branch['arms'][op]['occurrences']['all']
    count['distinct_native_view_target_pairs_among_witnesses']=len(distinct_locations)
    save(dest,dict(checks=count,first_cold_job_with_higher_action_bytes=example,results_sha256=sha(result)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','source','out','result','dest'):p.add_argument(k,type=Path)
    p.add_argument('--branches',type=Path)
    a=p.parse_args();check(a.work,a.source,a.out,a.result,a.dest,a.branches)
