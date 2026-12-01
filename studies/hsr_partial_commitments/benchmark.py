"""Measure complete physically acquired PCD replay time with cold feature caches."""
import argparse
from collections import Counter,defaultdict
from contextlib import redirect_stdout
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import scipy
from acquire import replay
from fields import OPEN,make_card
from run import NativeBroker,population
from replay import Visual

SEED=236021
NREP=6


def arm(work,visual,sample,mode):
    room,old,cards,route,gallery,cut=sample
    broker=NativeBroker(work,visual/'current_geometry')
    reader=Visual(gallery)
    payload=[make_card(c,[old,int(c['plane']),OPEN],'2',mode) for c in cards]
    result=replay(room,old,payload,route,reader,cut,'2',mode,broker.day)
    return result,broker.read_count


def check(result,expected,mode):
    assert result==expected
    return dict(grants=sum(len(d['opens']) for d in result['dates']),
                all_pcd_bytes=sum(d['pcd_bytes'] for d in result['dates']),
                all_table_bytes=sum(d['table_bytes'] for d in result['dates']))


def metadata(pin,allowed):
    identity=Path('/proc/cpuinfo').read_text()
    cpu=next(x.split(':',1)[1].strip() for x in identity.splitlines() if x.startswith('model name'))
    config=io.StringIO()
    with redirect_stdout(config):np.show_config()
    def get(path):
        p=Path(path)
        return p.read_text().strip() if p.exists() else None
    return dict(cpu_model=cpu,logical_cpu_count=len(allowed),pinned_logical_cpu=pin,
                core_siblings=get(f'/sys/devices/system/cpu/cpu{pin}/topology/thread_siblings_list'),
                cpu_governor=get(f'/sys/devices/system/cpu/cpu{pin}/cpufreq/scaling_governor'),
                cgroup_cpu_max=get('/sys/fs/cgroup/cpu.max'),python=platform.python_version(),
                platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
                numerical_config=config.getvalue(),openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
                omp_threads=os.environ.get('OMP_NUM_THREADS'),page_cache='all source file bytes pre-read once before warm-up',
                seed=SEED,repetitions=NREP)


def run(args):
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    allowed=sorted(os.sched_getaffinity(0));pin=allowed[len(allowed)//2]
    os.sched_setaffinity(0,{pin})
    meta=metadata(pin,allowed)
    runs=json.loads(gzip.decompress(args.trace.read_bytes()))
    samples=[(room,old,cards,route,previous.gallery,cuts['0.8']) for room,old,cards,route,previous,cuts in population(args.visual,args.work)]
    assert len(samples)==11
    # Prime all hashed files before a timed run; later mmap/read caching follows host policy.
    for f in sorted((args.visual/'current_geometry').rglob('*.pcd')):
        f.read_bytes()
    for f in sorted((args.work/'support_geometry').rglob('*.json')):
        f.read_bytes()
    _=arm(args.work,args.visual,samples[0],'atomic')
    _=arm(args.work,args.visual,samples[0],'partial');del _
    rng=np.random.default_rng(SEED)
    initial=rng.integers(0,2,size=len(samples));records=[]
    for rep in range(NREP):
        for n in rng.permutation(len(samples)):
            sample=samples[n];room,old=sample[:2]
            modes=('atomic','partial') if (int(initial[n])+rep)%2==0 else ('partial','atomic')
            for order,mode in enumerate(modes):
                # Collect cyclic objects outside the timer; ordinary allocations and
                # interpreter GC during the measured call retain their normal behavior.
                gc.collect()
                faults0=resource.getrusage(resource.RUSAGE_SELF)
                w=time.perf_counter_ns();c=time.process_time_ns()
                ep,reads=arm(args.work,args.visual,sample,mode)
                end_c=time.process_time_ns();end_w=time.perf_counter_ns()
                faults=resource.getrusage(resource.RUSAGE_SELF)
                costs=check(ep,runs[f'0.8/2/{mode}/{room}/{old}'],mode)
                records.append(dict(rep=rep,room=room,old=old,order=order,mode=mode,
                              wall_s=(end_w-w)*1e-9,cpu_s=(end_c-c)*1e-9,
                              major_faults=faults.ru_majflt-faults0.ru_majflt,
                              minor_faults=faults.ru_minflt-faults0.ru_minflt,
                              native_reads=reads,**costs))
                del ep
            print(rep,room,old,flush=True)
        args.raw.write_text(json.dumps(dict(environment=meta,records=records),sort_keys=True,indent=2)+'\n')
    return records


def summarize(records):
    pop={(r['room'],r['old']) for r in records};assert len(records)==len(pop)*2*NREP
    summary={}
    for measure in ('wall_s','cpu_s'):
        group=defaultdict(list)
        for r in records:group[(r['room'],r['old'],r['mode'])].append(r[measure])
        windows={};byroom=defaultdict(Counter)
        for room,old in sorted(pop):
            aa=float(np.median(group[room,old,'atomic']));pp=float(np.median(group[room,old,'partial']))
            rec=Counter(atomic=aa,partial=pp,paired_difference=pp-aa)
            windows[room+'/'+str(old)]=rec;byroom[room].update(rec)
        total=Counter()
        for v in windows.values():total.update(v)
        delta=[v['paired_difference'] for v in windows.values()]
        rng=np.random.default_rng(SEED+1)
        sums=rng.choice(delta,size=(10_000,len(delta)),replace=True).sum(axis=1)
        reps=[]
        for rep in range(NREP):
            agg=Counter()
            for r in records:
                if r['rep']==rep:agg[r['mode']]+=r[measure]
            reps.append(dict(rep=rep,**agg,paired_difference=agg['partial']-agg['atomic']))
        ordered={}
        for partial_order in [0,1]:
            indexed={(r['room'],r['old'],r['rep']):r for r in records if r['mode']=='partial' and r['order']==partial_order}
            diffs=[indexed[r['room'],r['old'],r['rep']][measure]-r[measure] for r in records
                         if r['mode']=='atomic' and (r['room'],r['old'],r['rep']) in indexed]
            ordered['partial_'+('first' if partial_order==0 else 'second')]=float(np.mean(diffs))
        summary[measure]=dict(sum_window_medians=total,window_paired_interval=np.quantile(sums,[.025,.975]).tolist(),
                              by_room=byroom,by_window=windows,whole_corpus_repetitions=reps,
                              paired_mean_by_order=ordered)
    costs={}
    for mode in ['atomic','partial']:
        subset=[x for x in records if x['mode']==mode and x['rep']==0]
        costs[mode]={k:sum(r[k] for r in subset) for k in ['grants','native_reads','all_pcd_bytes','all_table_bytes']}
    return dict(timing=summary,one_complete_corpus_cost=costs,records=len(records),all_major_faults=sum(x['major_faults'] for x in records))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['work','visual','trace','raw','summary']:p.add_argument(k,type=Path)
    a=p.parse_args();samples=run(a);a.summary.write_text(json.dumps(summarize(samples),indent=2,sort_keys=True)+'\n')
