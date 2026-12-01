"""Run the official FAISS comparison from the original physical-view source and verify its outcomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OLDER=HERE.parent/'avd_learned_search'
spec=importlib.util.spec_from_file_location('source_optics',OLDER/'reproduce.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
FAMILIES=[('full',0),('scalar',2),('scalar',4),('scalar',8),('pq',64),('pq',512),('pq',1024),('pq',2048)]

def run(script,*args,env=None,cpus=None):
    settings=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    settings.update(env or {})
    command=[sys.executable,str(script),*(str(s) for s in args)]
    if cpus is not None:command=['taskset','-c',','.join(map(str,cpus))]+command
    subprocess.run(command,check=True,env=settings)

def check(actual,expected):
    if json.loads(actual.read_bytes())!=json.loads(expected.read_bytes()):raise ValueError(f'Different released result: {expected.name}')

def rebuild(a):
    import faiss
    import numpy as np
    if not (np.__version__=='1.26.4' and faiss.__version__=='1.12.0'):raise ValueError('Use numpy==1.26.4, faiss-cpu==1.12.0')
    work=a.work.resolve();work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):raise ValueError('Choose an empty output directory')
    archive,repo=original.sources(a.cache.resolve(),a.archive.resolve() if a.archive else None,a.repo.resolve() if a.repo else None)
    if a.prior:prior=a.prior.resolve()
    else:
        prior=work/'original'
        args=['--work',prior,'--cache',a.cache,'--archive',archive,'--repo',repo,'--reference-only']
        if a.native:args+=['--native',a.native]
        run(OLDER/'reproduce.py',*args)
    pq=work/'pq';pq.mkdir()
    run(HERE/'get_train.py',pq,archive,prior/'archive-index.txt',repo)
    cores=sorted(os.sched_getaffinity(0));partitions=[cores[i:i+2] for i in range(0,len(cores)-1,2)] or [cores]
    def fit(case):
        pos,m=case
        run(HERE/'train.py',pq,m,'--threads',2,env={'OMP_NUM_THREADS':'2'},cpus=partitions[pos%len(partitions)])
    with ThreadPoolExecutor(max_workers=min(4,len(partitions))) as pool:list(pool.map(fit,enumerate((64,512,1024,2048))))
    def acquire(case):
        family,n=case;name=family+str(n)
        run(HERE/'compare.py',prior,pq,family,n,prior/'sealed.json.gz',pq/f'actions-{name}.json.gz',pq/f'policy-{name}.json',pq/f'setup-{name}.json')
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(acquire,FAMILIES))
    run(HERE/'assemble.py',pq,work/'results.json',work/'offline_times.json')
    check(work/'results.json',HERE/'results.json')
    run(HERE/'verify.py',prior,pq,work/'verification.json')
    check(work/'verification.json',HERE/'verification.json')
    run(HERE/'packets.py',prior,pq,work/'packets')
    check(work/'packets'/'summary.json',HERE/'packet_summary.json')
    if not a.skip_timing:
        run(HERE/'timing.py',prior,pq,work/'timing.json','--cpu',a.cpu)
        run(HERE/'timing.py',prior,pq,work/'timing_native.json','--native-scan','--cpu',a.cpu)
    print('Verified original-source scores, rates, route hashes, ADC and actual ordered first-read payloads.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',required=True,type=Path)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-avd')
    for k in ('archive','repo','native','prior'):p.add_argument('--'+k,type=Path)
    p.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)))
    p.add_argument('--skip-timing',action='store_true',help='Verify behavioral evidence without remeasuring wall-clock times.')
    if sys.flags.optimize:p.error('Verification requires ordinary unoptimized Python.')
    rebuild(p.parse_args())
