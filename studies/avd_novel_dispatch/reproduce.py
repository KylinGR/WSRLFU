"""Reconstruct unseen-identity AVD dispatches and independent checks from the official Schmid release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OLDER=HERE.parent/'avd_learned_search'
SOURCE=HERE.parent/'mobile_interventional_sources'/'acquire.py'
spec=importlib.util.spec_from_file_location('official_avd_source',SOURCE)
acquire=importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquire)


def run(study,*args):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run([sys.executable,study,*map(str,args)],check=True,env=env)


def verify(actual,expected):
    if actual.read_bytes()!=expected.read_bytes():raise ValueError(f'Different result: {expected.name}')


def reproduce(a):
    work=a.work.resolve()
    if work.exists() and any(work.iterdir()):raise ValueError('Choose a new work directory')
    work.mkdir(exist_ok=True,parents=True)
    cache=a.cache.resolve()
    cache.mkdir(exist_ok=True,parents=True)
    archive=a.archive.resolve() if a.archive else cache/'ActiveVisionDataset.tar.gz'
    if not archive.exists():archive=acquire.fetch(cache,20)
    repo=a.repo.resolve() if a.repo else cache/'RL_for_AVOS'
    if not repo.exists():
        subprocess.run(['git','clone','--quiet',acquire.ORIGIN,repo],check=True)
        subprocess.run(['git','-C',repo,'checkout','--quiet',acquire.REVISION],check=True)
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==acquire.REVISION
    assert not subprocess.check_output(['git','-C',repo,'status','--porcelain','--','config.py','test_setups'])
    native=a.native.resolve() if a.native else work/'source'
    if not a.native:run(SOURCE,native,'--archive',archive)
    prior=a.prior.resolve() if a.prior else work/'original_calibration'
    if not a.prior:
        prior.mkdir()
        index=prior/'archive-index.txt'
        with index.open('w') as out:subprocess.run(['tar','-tzf',archive],check=True,stdout=out)
        run(OLDER/'prepare.py',prior,native,repo,archive,index)
        run(OLDER/'optics.py',prior,prior/'fit.json')
    novel=work/'novel';scored=work/'out';scored.mkdir()
    run(HERE/'prepare.py',native,repo,prior,archive,novel)
    fit=novel/'calibration'/'frozen.json';traces=novel/'traces'
    run(HERE/'run.py','fit',novel/'actor',novel/'calibration',fit)
    verify(fit,HERE/'frozen.json');verify(novel/'source.json',HERE/'source.json')
    def search(k):run(HERE/'run.py','acquire',novel/'actor',fit,traces,'--interface',k)
    with ThreadPoolExecutor(2) as pool:list(pool.map(search,('named','unnamed')))
    run(HERE/'score.py',novel,traces,scored/'results.json')
    run(HERE/'verify.py',novel,native,archive,scored/'verification.json')
    run(HERE/'check_scores.py',novel,native,scored/'results.json',scored/'score_verification.json')
    tapes=novel/'complete_tracking.json.gz'
    run(HERE/'matched.py','seal',novel/'actor',fit,tapes)
    run(HERE/'matched.py','score',novel,tapes,scored/'matched_results.json')
    for name in ('results.json','verification.json','score_verification.json','matched_results.json'):verify(scored/name,HERE/name)
    print('All source, fit, native-route and evaluation records match.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-avd')
    p.add_argument('--archive',type=Path);p.add_argument('--repo',type=Path)
    p.add_argument('--native',type=Path,help='Reuse source JSON extraction verified by the v10 study')
    p.add_argument('--prior',type=Path,help='Reuse the completed avd_learned_search original training workspace, including archive-index.txt')
    if sys.flags.optimize:p.error('Verification requires ordinary unoptimized Python.')
    reproduce(p.parse_args())
