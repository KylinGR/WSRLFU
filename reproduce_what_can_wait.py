"""Replay the v7 decision, sensor and trajectory results in isolated study directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / 'studies'
MANIFEST = ROOT / 'WHAT_CAN_WAIT_OBSERVATIONS.json'
STEPS = {
    'priced_archive_patrol': [
        ('analytic.py', 'analytic.json'), ('evaluate.py seal', 'fit_decisions.json'),
        ('evaluate.py score', 'results.json'),
        ('independent.py', 'independent.json'), ('envelope.py', 'envelope.json'),
        ('continuous_audit.py', 'continuous_audit.json'), ('transfer.py', 'transfer.json'),
        ('audit_native.py', 'native_audit.json'), ('check_traces.py', 'trace_checks.json'),
    ],
    'implementable_regret': [
        ('fixture.py', 'fixture.json'), ('design.py', 'frozen_policies.json'),
        ('audit.py', 'audit.json'), ('assessment.py', 'heldout.json'),
        ('nested.py', 'nested.json'), ('online.py verify', 'native_live_audit.json'),
    ],
    'branch_price_frontier': [('solve.py', 'results.json')],
    'archive_permission_value': [
        ('run.py fit', 'fit.json'), ('run.py test', 'results.json'), ('verify.py', 'verification.json'),
    ],
    'sequence_policy_audit': [
        ('evaluate.py fit', 'fit.json'), ('evaluate.py score', 'results.json'),
        ('verify.py', 'verification.json'),
    ],
}


def digest(p):
    h = sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def compare(a, b, location='output'):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError('Mismatched keys at ' + location)
        for k, value in a.items():
            compare(value, b[k], f'{location}/{k}')
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError('Mismatched list at ' + location)
        for i, (u,v) in enumerate(zip(a,b)):
            compare(u,v,f'{location}/{i}')
    elif isinstance(a, (float, int)) and not isinstance(a,bool) and isinstance(b,(float,int)):
        if not isclose(a,b,rel_tol=1e-9,abs_tol=1e-7):
            raise ValueError(f'Mismatched value at {location}: {a} vs {b}')
    elif a != b:
        raise ValueError(f'Mismatched value at {location}: {a} vs {b}')


def verify_output(study, workspace, name):
    expected = json.loads((STUDIES / study / name).read_bytes())
    actual = json.loads((workspace / 'studies' / study / name).read_bytes())
    if study == 'branch_price_frontier':
        for key in ('large_seconds','small_seconds'):
            expected.pop(key)
            actual.pop(key)
    if study == 'recourse_scaling' and name == 'native_preview.json':
        for payload in (actual, expected):
            payload['bounds'] = [{k: b[k] for k in ('width','cell_check','directed_max_side_minus_probe_and_reverse',
                                                   'region_counts','max_materialized_local_combinations')} for b in payload['bounds']]
    compare(expected, actual, study + '/' + name)


def command(workspace, study, args):
    path = workspace / 'studies' / study
    subprocess.run([sys.executable, str(path / args[0]), *map(str,args[1:])],
                   cwd=workspace,check=True, env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
                                                  'MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})


def extract(workspace, cache, override):
    spec = json.loads(MANIFEST.read_bytes())
    asset = override if override else cache / spec['file']
    if not asset.exists() and override is None:
        cache.mkdir(exist_ok=True, parents=True)
        base = 'https://github.com/KylinGR/WSRLFU/releases/download'
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
            tmp = Path(f.name)
        try:
            subprocess.run(['curl','-q','-fLsS','--retry','4','--output',str(tmp),f"{base}/{spec['tag']}/{spec['file']}"],check=True)
            if digest(tmp) != spec['sha256']:
                raise ValueError('Downloaded simulation archive did not match its published digest')
            tmp.replace(asset)
        finally:
            tmp.unlink(missing_ok=True)
    if digest(asset) != spec['sha256'] or asset.stat().st_size != spec['bytes']:
        raise ValueError('Incorrect simulation archive')
    with ZipFile(asset) as z:
        infos=z.infolist()
        if len(infos) != len(spec['members']) or {f.filename for f in infos} != set(spec['members']):
            raise ValueError('Unexpected archive membership')
        for f in infos:
            path = Path(f.filename)
            if path.is_absolute() or '..' in path.parts or path.parts[:2] not in (
                ('studies','priced_archive_patrol'),('studies','implementable_regret')):
                raise ValueError('Unsafe archive member')
            data = z.read(f)
            if sha256(data).hexdigest() != spec['members'][f.filename]:
                raise ValueError('Corrupt simulation entry '+f.filename)
            dest = workspace / path
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
    return len(spec['members'])


def copies(workspace, names):
    for name in names:
        out=workspace/'studies'/name
        if out.exists():
            raise ValueError('Use an empty work directory: '+str(out))
        shutil.copytree(STUDIES/name,out,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))


def numerical(workspace, mode, cache, override, timing):
    special=('recourse_scaling','deferred_receipt_model','rgb_alias_option','door_probe_patrol')
    if mode=='simulation':
        copies(workspace,(*STEPS,*special))
        n=extract(workspace,cache,override)
        def evaluate(study):
            files = []
            for raw,name in STEPS[study]:
                (workspace / 'studies' / study / name).unlink(missing_ok=True)
                command(workspace,study,raw.split())
                if raw == 'evaluate.py seal':
                    verify_output(study, workspace, 'evaluation_lock.json')
                if study == 'archive_permission_value' and raw == 'run.py fit':
                    verify_output(study, workspace, 'frozen_policies.json')
                if study == 'sequence_policy_audit' and raw.endswith(' fit'):
                    verify_output(study, workspace, 'frozen_realizations.json')
                verify_output(study,workspace,name)
                files.append(name)
            return study,files
        dependent_studies = ('sequence_policy_audit', 'archive_permission_value')
        with ThreadPoolExecutor(3) as pool:
            results = dict(pool.map(evaluate, (d for d in STEPS if d not in dependent_studies)))
        for study in dependent_studies:
            _, files = evaluate(study)
            results[study] = files
        more=scaling(workspace,timing)
        return {'simulation_archive_members':n,'regenerated_verified':results,**more}
    copies(workspace,special)
    return scaling(workspace,timing)


def scaling(workspace,timing):
    d='recourse_scaling'
    if timing:
        command(workspace,d,['benchmark.py'])
    command(workspace,d,['verify.py'])
    if not timing:
        verify_output(d,workspace,'verification.json')
    command(workspace,d,['native_preview.py'])
    verify_output(d,workspace,'native_preview.json')
    return {'scaling_completed':True,'reran_hardware_specific_timings':timing}


def native(workspace,cache,override):
    """Run on separately fetched robot assets; compare every generated exposure and trajectory."""
    shutil.copytree(STUDIES,workspace/'studies',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'fetch_onboard_robot.py',workspace/'fetch_onboard_robot.py')
    reference=workspace/'reference'
    extract(reference,cache,override)
    paid='priced_archive_patrol'
    mixture='implementable_regret'
    shutil.copytree(reference/'studies'/paid/'native'/'fit',workspace/'studies'/paid/'native'/'fit')
    subprocess.run([sys.executable,str(workspace/'fetch_onboard_robot.py')],cwd=workspace,check=True)
    os.environ.setdefault('MUJOCO_GL','egl')
    command(workspace,paid,['reintegrate_examples.py'])
    verified={}
    for name,folder in ((paid,'native/live'),(mixture,'native_live')):
        source=workspace/'studies'/name/folder
        count=0
        for sample in source.rglob('episode.json'):
            other=reference/'studies'/name/folder/sample.relative_to(source)
            a,b=json.loads(sample.read_bytes()),json.loads(other.read_bytes())
            compare(b,a,str(sample.relative_to(workspace)))
            import numpy as np
            from PIL import Image
            if {p.name for p in sample.parent.glob('*.png')} != {p.name for p in other.parent.glob('*.png')}:
                raise ValueError('Regenerated episode is missing camera exposures')
            for frame in sample.parent.glob('*.png'):
                with Image.open(frame) as fresh,Image.open(other.parent/frame.name) as target:
                    if not np.array_equal(np.asarray(fresh),np.asarray(target)):
                        raise ValueError('Regenerated pixels differ for '+str(frame.relative_to(workspace)))
            with np.load(sample.parent/'motion.npz') as fresh,np.load(other.parent/'motion.npz') as target:
                if set(fresh.files)!=set(target.files) or any(not np.array_equal(fresh[k],target[k]) for k in target.files):
                    raise ValueError('Regenerated motion differs for '+str(sample.relative_to(workspace)))
            count+=1
        if count!=(3 if name==paid else 2):raise ValueError('Incomplete native sample set')
        verified[name]=count
    return {'independent_physics_and_camera_runs':verified}


def field(workspace, cache, workers, ranges):
    prev='registered_ray_patrol'
    names=('office_cross_sensor_policy','uncertain_source_regret','two_station_disclosure',prev,'grandtour_model_audits')
    copies(workspace,names)
    prior=cache/'analysis'/'studies'/prev
    expected=json.loads((STUDIES/prev/'expected.json').read_bytes())['outputs']
    files=('measurements.json','certificate_decisions.json','depth_crosscheck.json')
    if not all((prior/f).exists() and digest(prior/f)==expected[f] for f in files):
        subprocess.run([sys.executable,str(ROOT/'reproduce_registered.py'),'--cache',str(cache),'--workers',str(workers)],check=True)
    for f in files:
        if digest(prior/f)!=expected[f]:
            raise ValueError('Native precursor failed checksum: '+f)
        shutil.copy2(prior/f,workspace/'studies'/prev/f)
    cam='office_cross_sensor_policy'
    command(workspace,cam,['freeze.py'])
    original=STUDIES/cam/'LOCK.sha256'
    if digest(original)!=digest(workspace/'studies'/cam/'LOCK.sha256'):
        raise ValueError('Rebuilt source manifest and preregistered camera choices do not match the lock')
    command(workspace,cam,['acquire.py',cache,ranges,'--workers',workers])
    command(workspace,cam,['score.py'])
    command(workspace,cam,['audit.py',cache,ranges])
    for f in ('results.json','verification.json'):verify_output(cam,workspace,f)
    unc='uncertain_source_regret'
    command(workspace,unc,['evaluate.py'])
    command(workspace,unc,['audit.py'])
    for f in ('results.json','verification.json'):verify_output(unc,workspace,f)
    station='two_station_disclosure'
    for script, output in [(['run.py', 'fit'], 'frozen.json'), (['run.py', 'test'], 'results.json'), (['verify.py'], 'audit.json')]:
        (workspace/'studies'/station/output).unlink(missing_ok=True)
        command(workspace,station,script)
        verify_output(station,workspace,output)
    return {'reconstructed_historical_inputs':list(files),'verified_raw_depth_and_aggregates':True,
            'verified_drift_stress':True,'verified_two_station_policy':True}


def obchange(workspace, archive, bags):
    study='obchange_reopened_positions'
    copies(workspace,[study])
    for args in (['extract.py',archive], ['replay.py'], ['search.py'], ['audit.py'],
                 ['native_rays.py',archive,bags/'scene2.bag',bags/'scene3.bag'], ['cache.py'],
                 ['source_audit.py',archive,bags], ['public_numbers.py','--check']):
        command(workspace,study,args)
    verify_output(study,workspace,'source_verification.json')
    return {'verified_objects':True,'verified_independent_depth_source':True,
            'verified_point_view_offset_classifications':1339}



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['simulation','native','scaling','field','obchange'])
    p.add_argument('--work',type=Path,help='Keep the isolated study outputs in this empty directory')
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-v7',help='Public simulation ZIP or original OpenLORIS source cache')
    p.add_argument('--asset',type=Path,help='An already downloaded versioned simulation ZIP')
    p.add_argument('--camera-cache',type=Path,help='Cache for OpenLORIS camera chunks')
    p.add_argument('--workers',type=int,default=16,help='Parallel range requests for field source')
    p.add_argument('--obchange-zip',type=Path,help='Full original ObChange.zip from TU Wien')
    p.add_argument('--kitchen-bags',type=Path,help='Directory containing the unmodified scene2.bag and scene3.bag')
    p.add_argument('--rerun-timings',action='store_true',help='Repeat resource-limited scaling measurements on this host')
    a=p.parse_args()
    if a.work and a.work.exists() and any(a.work.iterdir()):
        p.error('--work must be empty')
    if a.work and a.cache.resolve().is_relative_to(a.work.resolve()):
        p.error('Keep the source cache outside the work directory')
    if a.work:a.work.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='wsrlfu-v7-') as temp:
        w=a.work.resolve() if a.work else Path(temp);cache=a.cache.resolve()
        if a.mode=='obchange':
            if not a.obchange_zip or not a.kitchen_bags:
                p.error('obchange needs --obchange-zip and --kitchen-bags')
            result=obchange(w,a.obchange_zip.resolve(),a.kitchen_bags.resolve())
        elif a.mode=='field':
            result=field(w,cache,a.workers,a.camera_cache.resolve() if a.camera_cache else cache/'v7-camera')
        elif a.mode=='native':
            result=native(w,cache,a.asset)
        else:
            result=numerical(w,a.mode,cache,a.asset,a.rerun_timings)
        result['status']='passed'
        (w/'v7_verification.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
if __name__=='__main__':main()
