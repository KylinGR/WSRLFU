"""Offline signed-route experiment and theoretical controls on a writable scratch copy."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
OBS=Path('studies/reachable_rgb_handover')
THEORY=Path('studies/route_witness_audit')


def digest(path):return sha256(path.read_bytes()).hexdigest()


def checked_manifest():
    names=[]
    for s in (ROOT/'SHA256SUMS-ROUTE').read_text().splitlines():
        target,name=s.split('  ',1)
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT) or digest(path)!=target:raise RuntimeError('Release file mismatch: '+name)
        names.append(Path(name))
    return names


def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)


def prepare(work,base,paths):
    # Study code and sanitized records are from this overlay. Verify inherited v2 data before copying.
    for rel in paths:
        if rel.parts[0]=='studies' or rel.name=='replay_route_registry.py':copy(ROOT/rel,work/rel)
    locked=json.loads((work/OBS/'freeze.json').read_bytes())['sources']
    for name,checksum in locked.items():
        dest=work/OBS/name
        if not dest.exists():
            src=(base/'studies/learned_view_evidence/observer.joblib') if name=='observer.joblib' else (base/OBS/name).resolve()
            if not src.is_file():raise FileNotFoundError(f'Missing release v2 prerequisite: {src.name}. Overlay patrol-v2.0.0 or supply --v2-base.')
            copy(src,dest)
        if digest(dest)!=checksum:raise RuntimeError('Frozen prerequisite mismatch: '+name)


def run(folder,args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    done=subprocess.run([sys.executable,*map(str,args)],cwd=folder,env=env,
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if done.returncode:raise RuntimeError(f'{args[0]} failed:\n{done.stdout}')
    return done.stdout


def same(got,expected,what):
    if got!=expected:raise ValueError('Reproduction mismatch: '+what)


def load(p):return json.loads(p.read_bytes())


def check_curves(curves,outputs):
    for name,cell in outputs['controller'].items():
        _,ch,_=name.split('/')
        changes=curves['counts']['test'][ch]
        grade=cell['level']
        def at(key):
            return next(v for j,v in reversed(changes[key]) if j<=grade)
        for col,loss in enumerate(outputs['visit_failures_order']):
            # Here every fixed mask's chosen proof is stable under raising its minimum grade until withdrawal.
            same(at('family/'+loss),cell['visit_failures'][col],name+' '+loss)
        for schedule in ('adaptive','full'):
            for key in ('supported','true_unsupported','wrong','indeterminate','abstain','reads','early_supported','supported_positive'):
                same(at(schedule+'/'+key),cell[schedule]['total'].get(key,0),name+' '+key)


def verify(work,extra,metadata):
    obs=work/OBS;t=work/THEORY
    registry_args=['replay_route_registry.py']
    if metadata:registry_args+=['--metadata',str(metadata.resolve())]
    print(run(work,registry_args).strip(),flush=True)
    print(run(obs,['register_new.py','verify']).strip() or 'Original protocol, split, frozen observer and source code hashes verified.',flush=True)
    examples=json.loads(run(t,['examples.py']))
    same(examples,load(t/'examples.json'),'route counterexamples')
    if extra:
        truth=json.loads(run(t,['verify.py','exhaustive']))
        same(truth,load(t/'exhaustive.json'),'complete graph enumeration')
        fresh=json.loads(run(t,['verify.py','scales']))
        archived=load(t/'scales.json')
        def untimed(x):
            if isinstance(x,dict):return {k:untimed(v) for k,v in x.items() if not k.endswith('_s')}
            if isinstance(x,list):return [untimed(v) for v in x]
            return x
        same(untimed(fresh),untimed(archived),'scale-study outputs')
        print(f"Graph controls matched: {truth['connected_graphs']} connected graphs, {truth['proof_minima_checked']} candidate costs, {truth['budget_cells']} budget cells.",flush=True)
    for n in ('calibration_packet.json','calibration.sha256','results.json','grade_curves.json','drift_sensitivity.json'): (obs/n).unlink()
    run(obs,['evaluate_routes.py','calibrate']);run(obs,['evaluate_routes.py','test'])
    for n in ('calibration_packet.json','calibration.sha256','results.json'):
        same((obs/n).read_bytes(),(ROOT/OBS/n).read_bytes(),n)
    audit=json.loads(run(obs,['audit_routes.py','--full']))
    same(audit,load(ROOT/OBS/'public_audit.json'),'independent audit')
    run(obs,['grade_curves.py','grade_curves.json'])
    same((obs/'grade_curves.json').read_bytes(),(ROOT/OBS/'grade_curves.json').read_bytes(),'all-grade curves')
    run(obs,['drift_sensitivity.py'])
    same((obs/'drift_sensitivity.json').read_bytes(),(ROOT/OBS/'drift_sensitivity.json').read_bytes(),
         'unchanged, one-visit and one-percent post-evaluation sensitivity')
    print('Bounded-change sensitivities matched at all three guarded ranks on the intact data.',flush=True)
    results=load(obs/'results.json')
    check_curves(load(obs/'grade_curves.json'),results)
    c=results['controller']['batch/context/reachable']
    data=dict(protocol_verified=True,full_graphs=extra,records=[results['calibration_n'],results['test_m']],
              calibration_levels=audit['counts']['matched_cutoffs'],level_count=1002,
              primary_level=c['level'],primary_family_failures=c['visit_failures'],primary_issued=c['adaptive']['total'],
              paired_supported=results['paired_context_service'],exhaustive_graphs=771 if extra else None)
    print(json.dumps(data,indent=2,sort_keys=True))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-base',type=Path,default=ROOT,help='Existing patrol-v2.0.0 directory if overlay kept separately')
    p.add_argument('--full-graphs',action='store_true',help='Rerun all 771 small graphs and seven scalability regimes')
    p.add_argument('--metadata',type=Path,help='Optionally check the registry against the original official metadata CSV')
    p.add_argument('--json',type=Path,help='Write a new machine-readable check summary')
    p.add_argument('--prepare-source',type=Path,help='Prepare a new writable private directory for optional original image reconstruction, then exit')
    args=p.parse_args();paths=checked_manifest()
    if args.prepare_source:
        args.prepare_source.mkdir(parents=True,exist_ok=False)
        prepare(args.prepare_source,args.v2_base,paths)
        print(f'Prepared {args.prepare_source}; original image reconstruction instructions are in ROUTE_REPRODUCTION.md.')
    else:
        with TemporaryDirectory(prefix='route-proof-') as tmp:
            work=Path(tmp);prepare(work,args.v2_base,paths)
            output=verify(work,args.full_graphs,args.metadata)
        if args.json:
            with args.json.open('x') as f:json.dump(output,f,indent=2,sort_keys=True);f.write('\n')
