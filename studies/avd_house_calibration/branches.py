"""Apply a single counterfactual physical move and rerun each remainder on the frozen native graph."""
import argparse
from collections import Counter
from pathlib import Path
from study import Gallery,listed,read,save,seal,coscore,motion,tier,output,OPEN,STOP
import gzip,hashlib,json

def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def execute(work,out):
    data=load(out/'actors.json.gz');view=read(work/'test_actor.json');jobs=listed(work);g=Gallery(work)
    cfg=read(out/'fit.json')['fusion'];answers={}
    for op in ('f1','p80'):
        answers[op]=[]
        for job,ref,forks in zip(jobs,data[op+'/full/cold'],data[op+'/forks']):
            s,_,obj,_=job;full=ref['events'];entries=[]
            for fork in forks:
                at=fork['step'];fr,old,box=full[at];assert old==fork['track_next'] and box is None
                prefix=full[:at]+[[fr,fork['explore_next'],None]]
                counts=Counter(e[0] for e in prefix);frame=fork['explore_next'];seq=prefix.copy()
                for step in range(at+1,13):
                    row=view[s][frame];p=row['proposals'].get(str(obj));counts[frame]+=1
                    exp,follow=motion(row,counts,step,p[1] if p else None);v=coscore(g,p,obj)
                    act=output(tier(v,cfg[op],cfg['track']),follow,exp) if v is not None else exp
                    seq.append([frame,act,p[1] if act==STOP else None])
                    if act in (STOP,OPEN):break
                    frame=act
                assert len(seq)<=13 and seq[-1][1] in (STOP,OPEN)
                entries.append(seq)
            answers[op].append(entries)
    seal(out/'branch_actions.json.gz',answers)

def score(work,source,out,dest):
    from verify import intersect
    a=load(out/'actors.json.gz');alts=load(out/'branch_actions.json.gz');jobs=listed(work)
    raw={s:read(source/'source_members'/(s+'.json')) for s in {j[0] for j in jobs}}
    report={};samples={}
    def outcome(t,s,obj):
        fr,act,box=t[-1]
        if act==OPEN:return 'open'
        assert act==STOP and box==[raw[s][fr]['faster_rcnn_proposals'][i][obj-1] for i in (4,5,6,7)]
        return 'correct' if any(m[4]==obj and intersect(box,m[:4])>.3 for m in raw[s][fr]['bounding_boxes']) else 'wrong'
    for op in ('f1','p80'):
        counts={};sets={}
        for idx,(job,base,forks,alt) in enumerate(zip(jobs,a[op+'/full/cold'],a[op+'/forks'],alts[op])):
            room,_,obj,_=job;trace=base['events'];initial=outcome(trace,room,obj)
            assert len(forks)==len(alt)
            for f,z in zip(forks,alt):
                at=f['step'];fr=f['frame'];node=raw[room][fr]
                assert z[:at]==trace[:at] and z[at]==[fr,f['explore_next'],None] and z[at+1][0]==f['explore_next']
                for h,nextact,box in z:
                    if nextact not in (STOP,OPEN):assert nextact in [raw[room][h][m] for m in ['rotate_cw','rotate_ccw','forward','backward']]
                current=[node['faster_rcnn_proposals'][i][obj-1] for i in (4,5,6,7)]
                before='correct_cue' if any(m[4]==obj and intersect(current,m[:4])>.3 for m in node['bounding_boxes']) else 'wrong_cue'
                later=outcome(z,room,obj);cell=initial+'_to_'+later
                for group in ('all',before,'home/'+room,'target/'+str(obj)):
                    counts.setdefault(group,Counter())[cell]+=1;sets.setdefault(group,{}).setdefault(cell,set()).add(idx)
                key=f'{op}/{before}/{cell}'
                if key not in samples:
                    samples[key]=dict(job_index=idx,home=room,name=job[1],step=at,prefix_frame=fr,
                        chosen_track_next=f['track_next'],forced_search_next=f['explore_next'],
                        original_terminal=trace[-1],alternative_terminal=z[-1],original_views=len(trace),alternative_views=len(z))
        report[op]=dict(occurrences=counts,distinct_jobs_per_transition={g:{k:len(v) for k,v in d.items()} for g,d in sets.items()})
    save(dest,dict(arms=report,first_examples=samples,original_actions_sha256=sha(out/'actors.json.gz'),
                   alternate_actions_sha256=sha(out/'branch_actions.json.gz')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('execute','score'));p.add_argument('work',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path);p.add_argument('--result',type=Path);a=p.parse_args()
    if a.stage=='execute':execute(a.work,a.out)
    else:score(a.work,a.source,a.out,a.result)
