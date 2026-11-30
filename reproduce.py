"""Check publicly released numerical records, models and comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
S=ROOT/'studies'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def run(study,script,args=(),files=()):
    folder=S/study;before={name:(folder/name).read_bytes() for name in files}
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MUJOCO_GL='egl',MPLBACKEND='Agg',PYTHONHASHSEED='0')
    p=subprocess.run([sys.executable,str(folder/script),*map(str,args)],cwd=folder,env=env,capture_output=True)
    if p.returncode:raise RuntimeError(p.stdout.decode(errors='replace')[-1000:]+p.stderr.decode(errors='replace')[-2000:])
    for name,original in before.items():
        now=(folder/name).read_bytes()
        if original!=now:
            if name.endswith('.json'):
                assert similar(json.loads(original),json.loads(now)),name
            else:raise ValueError(name)
    print(f'{study}/{script}',', '.join(files),flush=True)
def similar(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(similar(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(similar(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)) and not isinstance(a,bool):return abs(a-b)<=1e-8*max(1,abs(a))
    return a==b
def verify_inputs(primary):
    manifest=json.loads((ROOT/'data_manifest.json').read_bytes())
    for name,rec in manifest.items():
        if primary and name.startswith('inspection-'):continue
        for rel,h in rec['files'].items():
            if not (ROOT/rel).exists():raise FileNotFoundError(f'{rel} — first run fetch.py {"primary" if primary else "simulation"}')
            if sha(ROOT/rel)!=h:raise ValueError(rel)
def verify_models():
    # Numerical scoring needs raw events and frozen analysis scripts. External Go2 software
    # is optional for this pass; present external files are always checksum-verified.
    for lock in ('priority_patrol','priority_confirmation'):
        for rel,h in json.loads((S/lock/'lock.json').read_bytes())['files'].items():
            p=ROOT/rel
            if not p.exists() and rel.startswith('studies/dog_passage/vendor/'):continue
            if not p.is_file() or sha(p)!=h:raise ValueError(rel)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['anonymous','primary','physics','planner','symbolic','stata'])
    cli.add_argument('--workers',type=int,default=6);cli.add_argument('--stata-dir',type=Path)
    opt=cli.parse_args();mode=opt.mode
    if mode=='anonymous':
        for s in ('reverie_survey','reverie_priority'):run(s,'offline.py',files=['offline_audit.json'])
    elif mode=='primary':
        verify_inputs(True);verify_models()
        # Immutable copies of both original scorers are used. Separate study scripts retain
        # strict full-environment locks when called directly for a source/physics audit.
        run('priority_patrol','public_score.py',files=['results.json'])
        run('priority_patrol','independent.py',files=['independent.json'])
        run('priority_patrol','transport_loss.py',files=['transport_loss.json'])
        run('priority_patrol','transport_audit.py',files=['transport_audit.json'])
        run('priority_patrol','priority_theorem.py')
        run('priority_confirmation','public_score.py',files=['results.json'])
        run('priority_confirmation','audit.py',files=['audit.json'])
        run('priority_confirmation','figure.py')
    elif mode=='physics':
        verify_inputs(True);verify_models()
        run('priority_patrol','live.py',['--workers',opt.workers],['live.json'])
        run('priority_patrol','figure.py',files=['figure_example.json'])
        run('priority_confirmation','figure.py')
    elif mode=='symbolic':
        verify_inputs(False)
        run('noisy_location_window','symbolic.py',files=['symbolic_results.json','symbolic_grid.csv'])
        run('noisy_location_window','motor.py',files=['motor_fit.json','motor_test.json'])
        run('noisy_location_window','verify.py',files=['audit.json'])
    elif mode=='planner':
        verify_inputs(False)
        q='online_inspection_planner'
        for st,files in [('tune',['tuning.json']),('score',['results.json','policies.json'])]:
            run(q,'run.py',[st,'--workers',opt.workers],files)
        run(q,'audit.py',files=['audit.json'])
        q+='/tower'
        run(q,'compare.py',['fit'],['fit.json'])
        run(q,'compare.py',['score','--workers',opt.workers],['results.json','policies.json'])
        run(q,'audit.py',files=['audit.json'])
    else:
        if not opt.stata_dir:cli.error('supply --stata-dir with the original 28 MIT files')
        raw=opt.stata_dir.resolve();q='stata_active_receipts';out=S/q/'heldout'
        run(q,'heldout.py',['--raw',raw,'--out',out,'--workers',opt.workers],['heldout/results.json'])
        run(q,'post_audit.py',['--raw',raw,'--results',out],['heldout/atomic_audit.json'])
        q='stata_return_robustness';run(q,'run.py',['--raw',raw],['fields.json','results.json'])
        run(q,'audit.py',['--raw',raw],['audit.json'])
if __name__=='__main__':main()
