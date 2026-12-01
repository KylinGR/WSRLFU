"""Recover the official sources and rerun the registered SafeVantage external comparator."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REV='9f508a1f6c360a0f5f7b00bc5abbb30492954e13'
MOLMO='1320b266d2b47aaa81c5f7a419cb9d3474e6994d'


def checkout(path,url,revision):
    if not path.exists():
        subprocess.run(['git','clone','--quiet',url,path],check=True)
        subprocess.run(['git','-C',path,'checkout','--quiet',revision],check=True)
    actual=subprocess.check_output(['git','-C',path,'rev-parse','HEAD'],text=True).strip()
    if actual!=revision:raise ValueError(f'{path} expected {revision}, found {actual}')


def main(a):
    for line in (HERE/'release.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    if a.check_release:print('Release checksums verified.');return
    if a.work is None:raise ValueError('Choose a writable work directory.')
    work=a.work.resolve();work.mkdir(parents=True,exist_ok=True)
    repo=a.repo.resolve() if a.repo else work/'safevantage'
    molmo=a.molmo.resolve() if a.molmo else work/'molmospaces'
    checkout(repo,'https://github.com/seanhlewis/safevantage.git',REV)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def call(script,*args):
        subprocess.run([sys.executable,HERE/script,*map(str,args)],env=env,check=True)
    def check(name):
        if (HERE/name).read_bytes()!=(work/name).read_bytes():raise ValueError(f'Recomputation mismatch: {name}')
    call('released.py',repo,work/'paired_reconstruction.json');check('paired_reconstruction.json')
    if a.only_published:return
    checkout(molmo,'https://github.com/allenai/molmospaces.git',MOLMO)
    env['PYTHONPATH']=str(molmo)+os.pathsep+env.get('PYTHONPATH','')
    manifest=HERE/'selection.json'
    assets=a.assets.resolve() if a.assets else work/'assets'
    xml=a.train_xml.resolve() if a.train_xml else assets
    original=a.original.resolve() if a.original else work/'training_vocabulary.json'
    if not a.original:call('fetch_inputs.py',repo,manifest,assets,original,'--workers',str(a.workers))
    adapted=work/'renderer_vocabulary.json'
    call('compare_names.py',repo,manifest,xml,original,adapted,work/'training_name_audit.json');check('training_name_audit.json')
    pilot=work/'pilot'
    call('render_pilot.py',repo,manifest,assets,original,adapted,pilot,'--workers',str(a.workers))
    call('planner.py',repo,pilot,original,adapted,'--workers',str(a.workers))
    call('histories.py',repo,pilot,adapted,work/'private_interventions.json',work/'intervention_results.json','--workers',str(a.workers));check('intervention_results.json')
    call('audit_pilot.py',repo,pilot,original,adapted,work/'pilot_results.json');check('pilot_results.json')
    print('All four outputs match the frozen release byte for byte.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','repo','molmo','assets','train-xml','original'):p.add_argument('--'+name,type=Path)
    p.add_argument('--check-release',action='store_true')
    p.add_argument('--only-published',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args())
