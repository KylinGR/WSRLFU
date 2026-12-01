"""Household-disjoint refit, original search and paired selective gallery consumers."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'avd_learned_search'))
from optics import Gallery,cutoff,overlap,read
from prepare import GROUPS
from search import Broker,episode,next_move,STOP,OPEN
from tiers import possibilities,output,tier,Witnesses

def save(p,obj):p.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
def seal(p,obj):p.write_bytes(gzip.compress(json.dumps(obj,sort_keys=True,separators=(',',':')).encode(),mtime=0))
def house(scan):return scan.rsplit('_',1)[0]
def listed(w):
    book=read(w/'test_jobs.json')
    return [tuple(t) for group in GROUPS for t in book[group]]
def calibrate(w,g):
    rows=read(w/'training.json');scores=[];visible=0;count=Counter();scans=set()
    for s,obj,frame,rec,truth in rows:
        scans.add(s);visible+=any(t[4]==obj for t in truth)
        if not rec or not rec[2]:continue
        groups=g.groups.get(str(obj),[])
        same_scan_out=[(ss,k) for ss,k in groups if ss!=s]
        strict=[(ss,k) for ss,k in groups if house(ss)!=house(s)]
        assert set(strict)<=set(same_scan_out)
        if not same_scan_out:continue
        count['legacy_scored']+=1
        count['legacy_sibling_available']+=(len(strict)!=len(same_scan_out))
        if not strict:continue
        assert all(house(ss)!=house(s) for ss,k in strict)
        count['strict_template_comparisons']+=len(strict)
        vals=[g.exact(rec[2],k) for ss,k in strict]
        scores.append((.5*(rec[0]+max(vals)),any(t[4]==obj and overlap(rec[1],t[:4])>.3 for t in truth)))
    testhomes={house(t[0]) for t in listed(w)};trainhomes={house(s) for s in scans};assert testhomes.isdisjoint(trainhomes)
    return dict(fusion=cutoff(scores,visible),training_scans=sorted(scans),training_homes=sorted(trainhomes),
                test_homes=sorted(testhomes),counts=count,calibration_scene_target_views=len(rows))
def motion(row,vis,step,box):
    exp=next_move(row['edges'],vis,'forward') if step<12 else OPEN
    mid=(box[0]+box[2])*.5 if box else 960
    pref='rotate_ccw' if mid<640 else ('rotate_cw' if mid>1280 else 'forward')
    follow=next_move(row['edges'],vis,pref) if step<12 else OPEN
    return exp,follow
def second(g,graph,ticket,sign,track):
    s,_,obj,frame=ticket;refs=g.keys(obj);vis=Counter();events=[];first=None
    for step in range(13):
        node=graph[s][frame];vis[frame]+=1;rec=node['proposals'].get(str(obj))
        exp,follow=motion(node,vis,step,rec[1] if rec else None);action=exp;bb=None
        if rec and rec[2] and refs:
            score,box,feat=rec;value=.5*(score+max(g.exact(feat,k) for k in refs))
            cls=tier(value,sign,track);action=output(cls,follow,exp)
            if action==STOP:
                if first is None:first=frame
                if frame==first:action=follow
                else:bb=box
        events.append([frame,action,bb])
        if action in (STOP,OPEN):break
        frame=action
    return events
def coscore(g,rec,obj):
    return .5*(rec[0]+max(g.exact(rec[2],k) for k in g.keys(obj))) if rec and rec[2] and g.keys(obj) else None
def actors(work,out):
    out.mkdir(parents=True,exist_ok=True);g=Gallery(work);cal=calibrate(work,g);save(out/'fit.json',cal)
    roster=listed(work);graph=read(work/'test_actor.json');allruns={}
    for cutoff_name in ('f1','p80'):
        sig=cal['fusion'][cutoff_name];tr=cal['fusion']['track'];lev=dict(sign=sig,track=tr)
        for mode in ('full','naive','permanent','reopen'):
            b=0 if mode=='full' else 4;bro=Broker(work,b,mode)
            for cache in (('cold','shared') if mode=='reopen' else ('cold',)):
                kept=set();run=[]
                for job in roster:
                    bro.observed.clear();r=episode(bro,job,lev,b,mode,kept if cache=='shared' else set())
                    assert set(x[1] for x in bro.observed)==set(x[0] for x in r['events'])
                    run.append(r)
                allruns[f'{cutoff_name}/{mode}/{cache}']=run
        choice=[];second_views=[]
        for job,ref in zip(roster,allruns[f'{cutoff_name}/full/cold']):
            s,n,obj,_=job;vis=Counter();choices=[]
            for step,(frame,act,box) in enumerate(ref['events']):
                row=graph[s][frame];vis[frame]+=1;p=row['proposals'].get(str(obj))
                exp,follow=motion(row,vis,step,p[1] if p else None);val=coscore(g,p,obj)
                cat=tier(val,sig,tr) if val is not None else 'search';assert act==output(cat,follow,exp)
                if cat=='track' and exp!=follow and exp!=OPEN and follow!=OPEN:
                    choices.append(dict(step=step,frame=frame,track_next=follow,explore_next=exp,score=val))
            choice.append(choices)
            second_views.append(second(g,graph,job,sig,tr))
        allruns[cutoff_name+'/forks']=choice;allruns[cutoff_name+'/second']=second_views
    seal(out/'actors.json.gz',allruns)

def consumers(work,out):
    data=json.loads(gzip.decompress((out/'actors.json.gz').read_bytes()))
    g=Gallery(work);proof=Witnesses(g);graph=read(work/'test_actor.json');jobs=listed(work);cal=read(out/'fit.json')['fusion']
    all_consumers={};witness_specs={}
    for op in ('f1','p80'):
        sig=cal[op];tr=cal['track']
        for cache in ('cold','shared'):
            for demand in ('tier','action'):
                bought=set();summaries=set();logs=[]
                for i,job in enumerate(jobs):
                    if cache=='cold':bought.clear();summaries.clear()
                    s,n,obj,initial=job;reg=g.keys(obj);vis=Counter();fresh=set();heads=set();amb=[]
                    for step,(frame,expected,bb) in enumerate(data[op+'/full/cold'][i]['events']):
                        row=graph[s][frame];p=row['proposals'].get(str(obj));vis[frame]+=1
                        exp,follow=motion(row,vis,step,p[1] if p else None)
                        if not p or not p[2] or not reg:assert expected==exp;continue
                        score,box,feat=p;heads.update(set(reg)-summaries);summaries.update(reg)
                        lo,hi,_=g.interval(feat,reg,4);lo=lo.copy();hi=hi.copy()
                        for j,k in enumerate(reg):
                            if k in bought:lo[j]=hi[j]=g.exact(feat,k)
                        while True:
                            opts=possibilities(.5*(score+lo.max()),.5*(score+hi.max()),sig,tr)
                            acts={output(t,follow,exp) for t in opts}
                            if len(opts)==1 or (demand=='action' and len(acts)==1):
                                assert acts=={expected}
                                if len(opts)>1 and expected!=OPEN:
                                    assert opts=={'track','search'} and follow==exp
                                    locked=tuple(j for j,k in enumerate(reg) if k in bought)
                                    event=proof.prove(feat,reg,locked,4,score,sig,tr)
                                    receipt=None
                                    if event:
                                        before,after,changes=event
                                        assert min(before,after)<tr<=max(before,after)<sig
                                        example=dict(scene=s,target=obj,current=frame,feature=feat,locked=locked,
                                            changed=changes,original_score=before,alternative_score=after,tracking_cutoff=tr,report_cutoff=sig,
                                            current_proposal_confidence=score)
                                        receipt=hashlib.sha256(json.dumps(example,sort_keys=True).encode()).hexdigest()
                                        witness_specs[receipt]=example
                                    amb.append([step,frame,expected,receipt])
                                break
                            free=[j for j,k in enumerate(reg) if k not in bought];assert free
                            j=max(free,key=lambda j:(hi[j],-j));k=reg[j];fresh.add(k);bought.add(k);lo[j]=hi[j]=g.exact(feat,k)
                    if demand=='action':
                        other=data[f'{op}/reopen/{cache}'][i]
                        assert other['purchases']==sorted(fresh) and other['events']==data[op+'/full/cold'][i]['events']
                    logs.append(dict(fine=len(fresh),bytes=sum(g.price(k,4,'full') for k in fresh)+sum(g.price(k,4,'reopen') for k in heads),ambiguous=amb))
                all_consumers[f'{op}/{cache}/{demand}']=logs
    seal(out/'consumer.json.gz',dict(streams=all_consumers,witnesses=witness_specs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('actors','consumers'))
    for k in ('work','out'):p.add_argument(k,type=Path)
    a=p.parse_args();{'actors':actors,'consumers':consumers}[a.stage](a.work,a.out)
