"""Rebuild registered search/geometry controls from the original authors' public artifacts."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import os
import subprocess
import sys
from urllib.request import urlopen

import acquire
from geometry_audit import EXPECTED as GEOMETRY_SHA

HERE=Path(__file__).resolve().parent
GEOMETRY_URL=('https://drive.usercontent.google.com/download?'
             'id=1x6uE4FJX6uGDJkZw_RMV_h_5FO3m_p68&export=download&confirm=t')


def validate(src, reference):
    if src.read_bytes()!=reference.read_bytes():
        raise ValueError(f'Computed {src.name} differs from the released reference')
    return sha256(src.read_bytes()).hexdigest()


def run(mode, work, cache, arc, repo, geom):
    work.mkdir(exist_ok=True,parents=True)
    if any(work.iterdir()):raise ValueError('Use an empty work directory')
    cache.mkdir(exist_ok=True,parents=True)
    result={}
    def execute(script,*args):
        subprocess.run([sys.executable,HERE/script,*args],cwd=work,check=True,
                       env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    if mode in ('all','native'):
        if repo is None:
            repo=cache/'RL_for_AVOS'
            if not repo.exists():
                subprocess.run(['git','clone','--quiet',acquire.ORIGIN,repo],check=True)
                subprocess.run(['git','-C',repo,'checkout','--quiet',acquire.REVISION],check=True)
        rev=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
        if rev!=acquire.REVISION:raise ValueError('Unexpected comparator source revision')
        if subprocess.check_output(['git','-C',repo,'status','--porcelain','--','config.py','test_setups']).strip():
            raise ValueError('Modified source thresholds or official episode files')
        if arc is None:
            existing=cache/'ActiveVisionDataset.tar.gz'
            arc=existing if existing.is_file() else acquire.fetch(cache,20)
        extract=acquire.split(arc,work)
        if extract!=json.loads((HERE/'source_index.json').read_bytes()):
            raise ValueError('The compressed author archive or extracted member provenance differs')
        for phase,name in [('fit','fit.json'),('acquire','actions.json.gz'),('score','results.json')]:
            execute('study.py',phase,work,repo,work/name)
        execute('verify.py',work,repo,work/'results.json',work/'verification.json')
        for name in ('fit.json','results.json','verification.json'):
            result[name]=validate(work/name,HERE/name)
    if mode in ('all','geometry'):
        if geom is None:
            geom=cache/'Taioli_data_samples.zip'
            if not geom.exists():
                with urlopen(GEOMETRY_URL,timeout=45) as resp:data=resp.read()
                if sha256(data).hexdigest()!=GEOMETRY_SHA:raise ValueError('Planner sample hash mismatch')
                geom.write_bytes(data)
        execute('geometry_audit.py',geom,work/'geometry.json')
        result['geometry.json']=validate(work/'geometry.json',HERE/'geometry.json')
        execute('geometry_all.py',cache/'pose-exports',geom,work/'geometry_cohort.json')
        result['geometry_cohort.json']=validate(work/'geometry_cohort.json',HERE/'geometry_cohort.json')
    print(json.dumps({'status':'passed','hashes':result},indent=2,sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('all','native','geometry'),default='all',nargs='?')
    parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-avd')
    parser.add_argument('--archive',type=Path,help='Local original Schmid compressed tar archive')
    parser.add_argument('--repo',type=Path,help='Optional pinned comparison author Git checkout')
    parser.add_argument('--geometry-zip',type=Path,help='Optional local planner sample ZIP')
    a=parser.parse_args()
    run(a.mode,a.work.resolve(),a.cache.resolve(),a.archive.resolve() if a.archive else None,
        a.repo.resolve() if a.repo else None,a.geometry_zip.resolve() if a.geometry_zip else None)
