"""Adjudicate strictly frozen source routes, signed boxes, and competing adjacent recorded views."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json
from pathlib import Path
from study import Gallery,coscore,listed,read,overlap,STOP,OPEN,save

def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def grade(work,source,out,dest):
    run=load(out/'actors.json.gz');consumer=load(out/'consumer.json.gz')['streams'];old=load(work/'sealed.json.gz')
    book=listed(work);homes=sorted({j[0] for j in book});ids=sorted({j[2] for j in book});names={j[2]:j[1] for j in book};g=Gallery(work)
    allcells=['all']+['home/'+s for s in homes]+['target/'+str(k) for k in ids]+['cell/'+s+'/'+str(k) for s in homes for k in ids]
    def cells(job):
        s,_,obj,_=job
        return ['all','home/'+s,'target/'+str(obj),'cell/'+s+'/'+str(obj)]
    graphs=read(work/'test_actor.json');truth=read(work/'test_evaluation.json')
    raw={s:read(source/'source_members'/(s+'.json')) for s in homes}
    def inspect(s,obj,frame):
        node=raw[s][frame];assert node['bounding_boxes']==truth[s][frame]
        labels=[r[:4] for r in node['bounding_boxes'] if r[4]==obj]
        prop=graphs[s][frame]['proposals'].get(str(obj))
        if not prop:return dict(visible=bool(labels),correct=False,iou=0,box=None,score=None)
        orig=node.get('faster_rcnn_proposals');assert prop[1]==[orig[k][obj-1] for k in (4,5,6,7)]
        iou=max((overlap(prop[1],x) for x in labels),default=0.)
        return dict(visible=bool(labels),correct=iou>.3,iou=iou,box=prop[1],score=coscore(g,prop,obj))
    def outcome(s,obj,trace):
        frame,action,box=trace[-1]
        if action==OPEN:return 'open'
        assert action==STOP and box==inspect(s,obj,frame)['box']
        return 'correct' if inspect(s,obj,frame)['correct'] else 'wrong'
    reports={};samples={}
    for op in ('f1','p80'):
        for cache in ('cold','shared'):
            tab={k:Counter() for k in allcells};unique={k:set() for k in allcells}
            for idx,job in enumerate(book):
                scene,_,obj,_=job;groups=cells(job);full=run[op+'/full/cold'][idx]['events']
                changed=old[op+'/0/full/cold'][idx]['events']!=full
                tier=consumer[f'{op}/{cache}/tier'][idx];act=consumer[f'{op}/{cache}/action'][idx]
                w=[e for e in act['ambiguous'] if e[-1] is not None]
                action=outcome(scene,obj,full)
                c=Counter(jobs=1,views=len(full),full_correct=action=='correct',full_wrong=action=='wrong',full_open=action=='open',
                    full_changed_vs_scan_calibration=changed,action_fine_reads=act['fine'],tier_fine_reads=tier['fine'],
                    action_bytes=act['bytes'],tier_bytes=tier['bytes'],jobs_with_lower_bytes=act['bytes']<tier['bytes'],
                    jobs_with_equal_bytes=act['bytes']==tier['bytes'],jobs_with_more_bytes=act['bytes']>tier['bytes'],
                    provable_actions_tier_bounds_open=len(act['ambiguous']),witnessed_compatible_opposite_tiers=len(w),
                    bounds_only=len(act['ambiguous'])-len(w),witness_first_action=sum(e[0]==0 for e in w),
                    witness_later_action=sum(e[0]>0 for e in w))
                for mode in ('naive','permanent'):
                    trace=run[op+'/'+mode+'/cold'][idx]['events'];o=outcome(scene,obj,trace)
                    c[mode+'_changed']+=trace!=full;c[mode+'_'+o]+=1
                confirmed=run[op+'/second'][idx];later=outcome(scene,obj,confirmed)
                c['defer_first/'+action+'_to_'+later]+=1;c['defer_first_views']+=len(confirmed)
                if action!='open':
                    assert len(full)<=len(confirmed)
                    assert [e[0] for e in full]==[e[0] for e in confirmed[:len(full)]]
                    if later!='open':assert full[-1][0]!=confirmed[-1][0]
                    skey=op+'/defer/'+action+'_to_'+later
                    if skey not in samples:
                        samples[skey]=dict(catalog_index=idx,home=scene,target=obj,original_frame=full[-1][0],
                            deferred_terminal_frame=confirmed[-1][0],original_target=inspect(scene,obj,full[-1][0]),deferred_state=later,
                            deferred_target=inspect(scene,obj,confirmed[-1][0]),original_views=len(full),deferred_views=len(confirmed))
                for f in run[op+'/forks'][idx]:
                    step=f['step'];frame=f['frame'];ta=f['track_next'];ex=f['explore_next']
                    assert full[step][:2]==[frame,ta] and full[step+1][0]==ta
                    neighbors={raw[scene][frame].get(name) for name in ('rotate_cw','rotate_ccw','forward','backward')}
                    assert ta!=ex and ta in neighbors and ex in neighbors
                    current,follow,explore=(inspect(scene,obj,k) for k in (frame,ta,ex))
                    assert current['score']==f['score']
                    direction=('both' if follow['correct'] and explore['correct'] else 'track_only' if follow['correct'] else 'search_only' if explore['correct'] else 'neither')
                    current_ok='correct' if current['correct'] else 'wrong'
                    c['track_fork/'+current_ok+'/'+direction]+=1
                    skey=op+'/track_fork/'+current_ok+'/'+direction
                    if skey not in samples:
                        samples[skey]=dict(catalog_index=idx,home=scene,target=obj,step=step,frame=frame,track_next=ta,search_next=ex,
                          current=current,chosen_track=follow,alternative_search=explore,eventual_full_outcome=action,
                          eventual_full_frame=full[-1][0],eventual_full_steps=len(full)-1)
                for key in groups:
                    tab[key].update(c);unique[key].update(e[-1] for e in w)
            for key in tab:tab[key]['distinct_witness_feature_certificates']=len(unique[key])
            reports[op+'/'+cache]=tab
    save(dest,dict(source_hashes={k:sha(out/k) for k in ('fit.json','actors.json.gz','consumer.json.gz')},operating_points=reports,
        fit=read(out/'fit.json'),target_names=names,first_examples_by_preregistered_order=samples))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','source','out','dest'):p.add_argument(k,type=Path)
    a=p.parse_args();grade(a.work,a.source,a.out,a.dest)
