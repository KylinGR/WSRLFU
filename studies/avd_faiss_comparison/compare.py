"""Freeze full, scalar and official FAISS product-quantized actions and score against the original source."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import faiss

from model import OpticModel,one,GROUPS,read,STOP


def overlap(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    den=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
    return w*h/den if den>0 else 0


def load_data(work):
    graph=read(work/'test_actor.json');jobs=read(work/'test_jobs.json');cal=read(work/'fit.json')['fusion']
    return graph,[(grp,t) for grp in GROUPS for t in jobs[grp]],cal


def run(work,pqwork,family,param,reftrace,sealed,result,timelog):
    faiss.omp_set_num_threads(1)
    graph,jobs,cut=load_data(work)
    start=time.perf_counter_ns()
    model=OpticModel(work,pqwork/f'index-{param}.faiss',family,param)
    prep=(time.perf_counter_ns()-start)/1e6
    rdata=json.loads(gzip.decompress(reftrace.read_bytes()))
    logs={};metrics={}
    for op in ('f1','p80'):
        opts=(cut[op],cut['track'])
        for mode in (('full',) if family=='full' else ('direct','reopen','permanent')):
            for state in (('cold','shared') if mode in ('full','reopen') else ('cold',)):
                ledger=Counter();allheads=set();allgrants=set();cache=set();memo={};roster=[]
                for idx,(group,job) in enumerate(jobs):
                    events,heads,got,av=one(model,graph,job,opts,mode,cache if state=='shared' else set(),memo)
                    reference=rdata[f'{op}/0/full/cold'][idx]['events']
                    if mode in ('full','reopen'):assert events==reference,(family,param,op,mode,state,idx)
                    roster.append(events)
                    born=heads-allheads if state=='shared' else heads
                    ledger['header_bytes']+=sum(model.sizes[k][1 if mode!='direct' else 2] for k in born)
                    ledger['fine_bytes']+=sum(model.sizes[k][0] for k in got)
                    ledger['grants']+=len(got);ledger['headers']+=len(born)
                    ledger['jobs_reopening']+=bool(got)
                    allheads.update(heads);allgrants.update(got)
                key='/'.join((op,mode,state))
                ledger['wire_preinstalled']=ledger['header_bytes']+ledger['fine_bytes']
                ledger['unique_role_headers']=len(allheads);ledger['unique_role_full']=len(allgrants)
                ledger['wire_with_dictionary_once']=ledger['wire_preinstalled']+model.dictionary_wire
                ledger['once_only_read_preinstalled']=sum(model.sizes[k][1 if mode!='direct' else 2] for k in allheads)+sum(model.sizes[k][0] for k in allgrants)
                ledger['all_registered_storage_including_dictionary']=model.dictionary_wire+sum((v[0] if mode in ('full','reopen') else 0)+(v[2] if mode=='direct' else (v[1] if mode in ('reopen','permanent') else 0)) for v in model.sizes.values())
                metrics[key]={'traffic':ledger};logs[key]=roster
    sealed.write_bytes(gzip.compress(json.dumps(logs,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    # No current annotations are accessed before the entire set of policy routes above has been sealed.
    labels=read(work/'test_evaluation.json')
    for key,roster in logs.items():
        op=key.split('/')[0];groups=defaultdict(Counter)
        for i,((group,(scene,name,obj,initial)),events) in enumerate(zip(jobs,roster)):
            frame,why,box=events[-1];rr=rdata[f'{op}/0/full/cold'][i]['events']
            matches={int(c[4]) for c in labels[scene][frame] if box and overlap(box,c[:4])>.3}
            present=any(int(c[4])==obj for c in labels[scene][frame]);signed=why==STOP;ok=signed and obj in matches
            c=Counter(jobs=1,views=len(events),signed=signed,correct=ok,open=not signed,
                      wrong_other=signed and bool(matches) and not ok,
                      unconfirmed_with_target=signed and not matches and present,unconfirmed_without_target=signed and not matches and not present,
                      changed_route_and_or_report=events!=rr,changed_camera_sequence=[a[0] for a in events]!=[a[0] for a in rr],
                      different_start_decision=events[0]!=rr[0])
            for n in ('all',group,scene):groups[n].update(c)
        metrics[key]['outcomes']=groups
    result.write_text(json.dumps(dict(family=family,param=param,native_dictionary_bytes=model.dictionary_bytes,
         lossless_dictionary_bytes=model.dictionary_wire,actions_sha256=hashlib.sha256(sealed.read_bytes()).hexdigest(),arms=metrics),
         sort_keys=True,indent=2)+'\n')
    timelog.write_text(json.dumps(dict(gallery_setup_ms=prep),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','pqwork'):p.add_argument(name,type=Path)
    p.add_argument('family',choices=('full','scalar','pq'));p.add_argument('param',type=int)
    for name in ('reftrace','sealed','result','timelog'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.work,a.pqwork,a.family,a.param,a.reftrace,a.sealed,a.result,a.timelog)
