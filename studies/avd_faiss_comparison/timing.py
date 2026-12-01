"""Host-run single-core timings with warmed raw inputs and fresh computation for each acquired frame."""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import time
import faiss
import numpy as np
from compare import load_data
from model import OpticModel,one,read
from optics import Vectors

CASES=[('full',0)]+[('scalar',b) for b in (2,4,8)]+[('pq',m) for m in (64,512,1024,2048)]


def measure(work,pqwork,output,cpu,native_scan=False):
    faiss.omp_set_num_threads(1)
    os.sched_setaffinity(0,{cpu})
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1' and os.environ.get('OMP_NUM_THREADS')=='1'
    graph,jobs,cut=load_data(work)
    selected=list(range(100))+list(range(400,500))
    warmup=selected[:5]+selected[100:105]
    options=(cut['f1'],cut['track'])
    vec=Vectors(work)
    paid={p[2] for scene in graph.values() for node in scene.values() for p in node['proposals'].values() if p and p[2]}
    resident={key:vec.get(key) for key in sorted(paid)}
    variants=[];models={};truth={}
    for family,param in CASES:
        if native_scan and family=='scalar':continue
        nam=family+str(param)
        models[nam]=OpticModel(work,pqwork/f'index-{param}.faiss',family,param,feature_loader=resident.__getitem__)
        records=json.loads(gzip.decompress((pqwork/f'actions-{nam}.json.gz').read_bytes()))
        modes=('full',) if family=='full' else ('direct','reopen','permanent')
        if native_scan and family=='pq':
            from verify import NativeADC
            models[nam]=NativeADC(models[nam],{job[2] for _,job in jobs});modes=('direct',)
        for mode in modes:
            # Direct and permanent never use full-vector history, hence their two cache states coincide.
            for state in (('cold','shared') if mode in ('full','reopen') and not native_scan else ('cold',)):
                key=(nam,mode,state)
                truth[key]=records[f'f1/{mode}/{state}']
                variants.append(key)
    def batch(key,indices,collect):
        nam,mode,state=key;model=models[nam];held=set();samples=[];calls=0;views=0
        for idx in indices:
            gb,j=jobs[idx];start=time.perf_counter_ns()
            trace,_,_,n=one(model,graph,j,options,mode,held if state=='shared' else set(),memo=None)
            duration=time.perf_counter_ns()-start
            assert trace==truth[key][idx],(key,idx)
            if collect:samples.append(duration)
            calls+=n;views+=len(trace)
        return samples,calls,views
    for key in variants:batch(key,warmup,False)
    results={key:[] for key in variants}
    # Rotate deterministically so that each family runs at different clock positions.
    for rep in range(3):
        start=(rep*11)%len(variants)
        for key in variants[start:]+variants[:start]:
            ns,calls,views=batch(key,selected,True)
            results[key].append(dict(wall_ns=ns,feature_score_calls=calls,views=views))
        print('completed timed repeat',rep+1,flush=True)
    rows={}
    for key,entries in results.items():
        totals=[sum(e['wall_ns'])/1e6 for e in entries]
        values=np.array([s for e in entries for s in e['wall_ns']])/1e6
        rows['/'.join(key)]=dict(repeat_total_ms=totals,median_batch_ms=float(np.median(totals)),
            per_job_p50_ms=float(np.median(values)),per_job_p95_ms=float(np.percentile(values,95)),
            feature_calls=[e['feature_score_calls'] for e in entries],views=[e['views'] for e in entries])
    model_name=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown')
    out=dict(cpu_model=model_name,cpu_affinity=[cpu],platform=platform.system()+' '+platform.machine(),python=platform.python_version(),
             faiss=faiss.__version__,faiss_build=faiss.get_compile_options(),numpy=np.__version__,openblas_threads=1,
             acquisition_frames_loaded_into_ram=len(paid),jobs_per_repeat=len(selected),repeats=3,warmup_jobs_per_case=len(warmup),
             variant_count=len(variants),all_measured_routes_reproduced=True,rows=rows)
    output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    (pqwork/('timing_native_episode_ns.json' if native_scan else 'timing_episode_ns.json')).write_text(json.dumps({'/'.join(k):v for k,v in results.items()},separators=(',',':'))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','pqwork','output'):p.add_argument(name,type=Path)
    p.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)))
    p.add_argument('--native-scan',action='store_true',help='Measure end-to-end C++ IndexPQ.search against the full baseline')
    a=p.parse_args();measure(a.work,a.pqwork,a.output,a.cpu,a.native_scan)
