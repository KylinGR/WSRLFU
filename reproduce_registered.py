#!/usr/bin/env python3
"""Reconstruct OpenLORIS logical evidence and heldout policies from the original authors' data."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'studies'/'registered_ray_patrol'
REV='cbc03108723d08322b23d0338680bffa9404cce9'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_addendum(study):
    expected=json.loads((STUDY/'weak_expected.json').read_text())
    outputs={}
    for script in ('weak_optimality.py','weak_audit.py','clock_sensitivity.py'):
        subprocess.run([sys.executable,str(study/script)],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    for name,digest in expected.items():
        actual=sha(study/name)
        if actual!=digest: raise ValueError((name,actual,digest))
        outputs[name]=actual
    return outputs

def weak_from_cache(cache):
    if not (cache/'sampling.json').is_file() or not (cache/'chunks').is_dir():
        raise ValueError('Supply the original native cache from a completed source reconstruction.')
    expected=json.loads((STUDY/'expected.json').read_text())
    if sha(cache/'truth.zip')!=expected['pose_archive_sha256']:
        raise ValueError('Original pose archive hash mismatch.')
    with tempfile.TemporaryDirectory(prefix='registered-weak-audit-') as work:
        for section in ('registered_ray_patrol','grandtour_model_audits'):
            dest=Path(work)/'studies'/section
            dest.mkdir(parents=True)
            for p in (ROOT/'studies'/section).glob('*.py'):
                shutil.copyfile(p,dest/p.name)
        d=Path(work)/'studies'/'registered_ray_patrol'
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1'}
        subprocess.run([sys.executable,str(d/'register.py'),str(cache)],env=env,check=True)
        subprocess.run([sys.executable,str(d/'certificate.py')],env=env,check=True)
        for name in ('measurements.json','certificate_decisions.json','certificate_results.json','source_audit.json'):
            if sha(d/name)!=expected['outputs'][name]:raise ValueError(('frozen input mismatch',name))
        out={'source_commit':REV,'frozen_inputs_from_original_sensor_chunks':4,
             'addendum_outputs':verify_addendum(d),'passed':True}
    (cache/'weak_reproduction.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

def execute(cache,workers,extras):
    cache.mkdir(parents=True,exist_ok=True);folder=cache/'analysis';folder.mkdir(exist_ok=True)
    for child in ('registered_ray_patrol','grandtour_model_audits'):
        d=folder/'studies'/child;d.mkdir(exist_ok=True,parents=True)
        for p in (ROOT/'studies'/child).glob('*.py'):shutil.copyfile(p,d/p.name)
    d=folder/'studies'/'registered_ray_patrol'
    def run(script,*args):
        subprocess.run([sys.executable,str(d/script),*map(str,args)],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    p=cache/'truth.zip'
    if not p.exists():subprocess.run(['curl','-q','--retry','4','-fsSL',f'https://huggingface.co/datasets/shixuesong/openloris-scene/resolve/{REV}/package/groundtruth.zip','-o',str(p)],check=True)
    expected=json.loads((STUDY/'expected.json').read_text());assert sha(p)==expected['pose_archive_sha256']
    if not (cache/'indices').exists() or len(list((cache/'indices').glob('*.json')))!=19:run('source.py',cache/'indices')
    run('acquire.py',cache,'--workers',workers)
    run('register.py',cache);run('evaluate.py');run('verify.py',cache);run('perturb.py',cache);run('source_manifest.py',cache);run('certificate.py');run('paired_visits.py');run('aggregates.py','--build')
    if extras:run('depth_crosscheck.py',cache);run('figure.py',cache)
    output={}
    for name,digest in expected['outputs'].items():
        if not extras and name in ('depth_crosscheck.json','figure_values.json'):continue
        actual=sha(d/name);assert actual==digest,(name,actual,digest);output[name]=actual
    result=dict(source_commit=REV,scientific_outputs=output,addendum_outputs=verify_addendum(d),passed=True)
    (cache/'reproduction.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,help='Persistent cache for original public sensor chunks and analysis. Default: new temporary directory.');p.add_argument('--workers',type=int,default=32);p.add_argument('--skip-depth-figure',action='store_true');p.add_argument('--summary-only',action='store_true',help='Verify visit-level aggregate arithmetic offline.');p.add_argument('--weak-from-cache',action='store_true',help='Recompute post-hoc weak and tie-broken results from a completed native sensor cache.');a=p.parse_args()
    if a.weak_from_cache:
        if a.cache is None:p.error('--weak-from-cache requires --cache DIRECTORY')
        weak_from_cache(a.cache.resolve());sys.exit(0)
    if a.summary_only:
        assert sha(STUDY/'aggregate_counts.json')==json.loads((STUDY/'expected.json').read_text())['outputs']['aggregate_counts.json']
        subprocess.run([sys.executable,str(STUDY/'aggregates.py')],check=True)
        add=json.loads((STUDY/'weak_expected.json').read_text())
        assert all(sha(STUDY/name)==digest for name,digest in add.items())
        subprocess.run([sys.executable,str(STUDY/'weak_audit.py'),'--summary-only'],check=True)
        clock=json.loads((STUDY/'clock_sensitivity.json').read_text())['configurations']
        print(json.dumps({name:{k:v.get('full_weak_certified',0) for k,v in item['cohorts'].items()} for name,item in clock.items()},indent=2));sys.exit(0)
    execute((a.cache or Path(tempfile.mkdtemp(prefix='registered-revisit-'))).resolve(),a.workers,not a.skip_depth_figure)
