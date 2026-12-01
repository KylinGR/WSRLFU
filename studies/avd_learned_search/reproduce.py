"""Recreate source-matched learned AVD search, compare both semantic consumers, and audit genuine views."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'mobile_interventional_sources'/'acquire.py'
spec=importlib.util.spec_from_file_location('released_avd_source',SOURCE)
acquire=importlib.util.module_from_spec(spec);spec.loader.exec_module(acquire)
SHA='326590f5da31a0bd35c86630cb86607ae2a56672ab1076612f605c7ec063404c'

def run(script,*args):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable,str(script),*(str(s) for s in args)],check=True,env=env)

def sources(cache,archive=None,repo=None):
    cache.mkdir(parents=True,exist_ok=True);archive=archive or cache/'ActiveVisionDataset.tar.gz'
    if not archive.exists():archive=acquire.fetch(cache,20)
    sha=hashlib.sha256()
    with archive.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):sha.update(part)
    assert sha.hexdigest()==SHA
    repo=repo or cache/'RL_for_AVOS'
    if not repo.exists():
        subprocess.run(['git','clone','--quiet',acquire.ORIGIN,repo],check=True)
        subprocess.run(['git','-C',repo,'checkout','--quiet',acquire.REVISION],check=True)
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==acquire.REVISION
    assert not subprocess.check_output(['git','-C',repo,'status','--porcelain','--','config.py','test_setups'])
    return archive,repo

def reproduce(a):
    work=a.work.resolve();work.mkdir(exist_ok=True,parents=True)
    if any(work.iterdir()):raise ValueError('Use an empty output directory')
    archive,repo=sources(a.cache.resolve(),a.archive.resolve() if a.archive else None,a.repo.resolve() if a.repo else None)
    native=a.native.resolve() if a.native else work/'source'
    if not a.native:run(SOURCE,native,'--archive',archive)
    prior=a.prior.resolve() if a.prior else work
    if not a.prior:
        ix=work/'archive-index.txt'
        with ix.open('w') as f:subprocess.run(['tar','-tzf',archive],stdout=f,check=True)
        run(HERE/'prepare.py',prior,native,repo,archive,ix)
    fit=work/'fit.json';trace=work/'sealed.json.gz'
    run(HERE/'optics.py',prior,fit)
    run(HERE/'search.py',prior,fit,trace)
    if a.reference_only:return
    results=work/'results.json';tiers=work/'tiers_results.json'
    # score.py reads the fit record stored beside its prepared source interfaces.
    if prior!=work:assert fit.read_bytes()==(prior/'fit.json').read_bytes()
    run(HERE/'score.py',prior,trace,results)
    run(HERE/'audit.py',prior,native,trace,results,work/'verification.json')
    run(HERE/'tiers.py',prior,trace,results,tiers)
    run(HERE/'check_witness.py',prior,native,trace,tiers,work/'tiers_verification.json')
    for name in ('results.json','tiers_results.json','verification.json','tiers_verification.json'):
        assert (work/name).read_bytes()==(HERE/name).read_bytes(),name
    print('Verified all source actions, tier witnesses, raw denial controls and score outputs.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',required=True,type=Path)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-avd')
    for k in ('archive','repo','native','prior'):p.add_argument('--'+k,type=Path)
    p.add_argument('--reference-only',action='store_true',help='Build source inputs, frozen calibration, and full reference traces for another study')
    if sys.flags.optimize:p.error('Verification requires ordinary unoptimized Python.')
    reproduce(p.parse_args())
