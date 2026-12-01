"""Drive unmodified native AVD environment dynamics on all independently sealed physical actions."""
import argparse,gzip,hashlib,json,subprocess,sys
from collections import Counter
from pathlib import Path
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def verify(repo,data,work,fit,outcomes,output):
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()=='86f684643cab23337d3aca5deb6e164fae52c63b'
    sys.path.insert(0,str(repo.resolve()))
    from ActiveVisualObjectSearch import ActiveVisualObjectSearchEnv
    raw=json.loads(gzip.decompress((work/'test_traces.json.gz').read_bytes()));reported=load(outcomes)
    assert file_sha(fit)==reported['fit_sha256'] and file_sha(work/'test_traces.json.gz')==reported['test_trace_sha256']
    trained=set(load(fit)['training_homes']);held={r['ticket'][4].rsplit('_',1)[0] for r in raw['never']};assert trained.isdisjoint(held) and len(trained)==12
    maps=[[0,0,1],[1,0,0],[2,0,0],[3,0,0],[4,0,0],[0,1,0],[0,2,0]]
    scenes={s:load(data/s/'annotations_new.json') for s in {r['ticket'][4] for r in raw['never']}}
    cache={};checks=Counter();base={};result={}
    for mode in ['never']+sorted(set(raw)-{'never'}):
        counts=Counter();trans=Counter()
        for r in raw[mode]:
            suite,idx,obj,start,s=r['ticket'];key=(suite,idx,tuple(tuple(ev) for ev in r['events']))
            if key not in cache:
                env=ActiveVisualObjectSearchEnv();env.cur_image_name=start;env.annotations=scenes[s];env.ids=[obj];env.target_object_idx=obj-1;env.target_object_id=obj
                env.object_proposal_detector='faster_rcnn';env.nof_steps=0;env.done=False;env.pred_boundary_box=None;env.set_of_visited_poses={start}
                env.create_observation=lambda:None;env.write_out_statistics=lambda:None
                for n,(fr,ref,q,dst) in enumerate(r['events'],1):
                    assert env.cur_image_name==fr
                    if ref!=q:
                        assert ref==0 and q>0 and r['first']['step']==n and dst and dst!=fr
                    _,reward,terminal,info=env.step(maps[q]);checks['independently_stepped_distinct_action_events']+=1
                    assert dst is None if q==0 else env.cur_image_name==dst
                    if terminal or q==0:
                        assert n==len(r['events']);break
                category='correct' if info['success'] else ('wrong' if q==0 else 'open')
                assert category!='open' or n==125
                cache[key]=(category,n)
            o,num=cache[key];counts[o]+=1;counts['actions']+=num
            if mode=='never':base[suite,idx]=o
            trans[base[suite,idx]+'_to_'+o]+=1
        report=reported['metrics'][mode]['all'];assert dict(trans)==report['transitions']
        for k in ('actions','correct','wrong','open'):assert counts[k]==report['counts'][k]
        result[mode]=counts;checks['method_job_comparisons']+=len(raw[mode])
    checks['distinct_complete_native_trajectories']=len(cache)
    output.write_text(json.dumps(dict(checks=checks,methods=result,training_physical_homes=len(trained),heldout_physical_homes=len(held),
                results_sha256=file_sha(outcomes),original_environment_source_sha256=file_sha(repo/'ActiveVisualObjectSearch.py')),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('repo','data','work','fit','outcomes','output'):p.add_argument(name,type=Path)
    a=p.parse_args();verify(a.repo,a.data,a.work,a.fit,a.outcomes,a.output)
