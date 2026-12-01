"""Rebuild the v8 mobile patrol, source calibration, timed receipts and blind HSR observations."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

from reproduce_evidence_scope import archive_path, evaluate_objects
from reproduce_what_can_wait import ROOT, STUDIES, command, compare, copies, extract, field, verify_output


def regenerate(work, study, steps):
    """Require each reported product to be newly generated before numerical comparison."""
    for name, scripts in steps:
        path = work / 'studies' / study / name
        path.unlink(missing_ok=True)
        for args in scripts:
            command(work, study, args)
        verify_output(study, work, name)


def patrol(work, cache, asset):
    calibration = 'calibration_before_patrol'
    sensitivity = 'patrol_price_sensitivity'
    copies(work, [calibration, sensitivity, 'archive_permission_value', 'sequence_policy_audit',
                  'priced_archive_patrol'])
    files = extract(work, cache, asset)
    regenerate(work, calibration, [('frozen.json', [['experiment.py', 'fit']]),
                                  ('results.json', [['experiment.py', 'score']])])
    regenerate(work, sensitivity, [('frozen.json', [['sweep.py', 'fit']]),
                                  ('results.json', [['sweep.py', 'test']]),
                                  ('verification.json', [['verify.py']])])
    audit = json.loads((work / 'studies' / sensitivity / 'verification.json').read_bytes())
    return {'verified_simulated_files': files, 'price_games': audit['game_count'],
            'independent_integer_solves': audit['new_integer_solves'],
            'independent_mixed_solves': audit['new_mixed_solves'],
            'seven_shift_values_verified': audit['counts']['heldout_shift_excesses'],
            'audited_calibration_fit_and_test': True}


def timed_receipts(work, cache, workers):
    study = 'office_timed_receipts'
    copies(work,[study])
    field(work,cache,workers,cache/'v7-camera')
    extra = cache/'v8-timed-laser'
    extra.mkdir(parents=True, exist_ok=True)
    for step in ('plan','acquire','score'):
        command(work, study, ['run.py', step, cache, extra, '--workers', workers])
    verify_output(study,work,'public_summary.json')
    command(work,study,['audit.py',cache,extra])
    verify_output(study,work,'verification.json')
    command(work,study,['figure.py',work/'office-timed-receipts.pdf'])
    return json.loads((work/'studies'/study/'verification.json').read_bytes())


def hsr(work, cache, archive):
    study = 'hsr_visual_witness'
    copies(work,[study])
    scratch = work/'hsr-local'
    scratch.mkdir()
    path = archive_path(cache,archive)
    for args in (['access.py', path, scratch],
                 ['geometry.py', scratch/'current_geometry', scratch/'candidates'],
                 ['rank.py', scratch/'dispatch', scratch/'candidates', scratch/'library', scratch/'blind_rankings'],
                 ['decide.py', scratch/'blind_rankings', scratch/'evaluation', scratch/'candidates', scratch/'sealed_decisions'],
                 ['evaluate.py', scratch, scratch/'results.json'],
                 ['independent_audit.py', scratch, scratch/'results.json', scratch/'independent_checks.json'],
                 ['error_types.py', scratch, scratch/'failure_types.json']):
        command(work,study,args)
    for name in ('results.json','independent_checks.json','failure_types.json'):
        compare(json.loads((STUDIES/study/name).read_bytes()),
                json.loads((scratch/name).read_bytes()),str(name))
    # Reconstruct the source-annotated memory control separately from the blind reader.
    # Its source and ranking permissions differ, so the reports remain distinct.
    evaluate_objects(work, path)
    dormant = 'hsr_dormant_output'
    copies(work, [dormant])
    prior = work/'studies'/'hsr_semantic_memory'
    out = work/'studies'/dormant/'regenerated.json'
    command(work, dormant, ['audit.py', prior/'traces.json.gz', prior/'public_summary.json', out])
    compare(json.loads((STUDIES/dormant/'results.json').read_bytes()), json.loads(out.read_bytes()))
    return {'blind_reader': json.loads((scratch/'independent_checks.json').read_bytes()),
            'verified_dormant_report_output': True}


def solvers(work, cache, asset, solver_cache):
    study = 'modern_robust_comparator'
    copies(work, [study, 'sequence_policy_audit'])
    extract(work, cache, asset)
    local = work/'studies'/study
    for name in ('fit.json','frozen.json','results.json','blind_menu_frozen.json','blind_menu_results.json',
                 'verification.json','upstream_benchmarks.json'):
        (local/name).unlink()
    env = {**os.environ,'ROBUST_SOLVER_CACHE':str(solver_cache)}
    subprocess.run(['bash', str(local/'reproduce.sh')],cwd=local,env=env,check=True)
    verify_output(study,work,'verification.json')
    def model_output(folder, name):
        data = json.loads((folder/name).read_bytes())
        if name=='results.json':
            # Timings and hashes are separately checked by the sealed-run scripts.
            data.pop('policy_sha256')
            for regime in data['regimes'].values():
                regime.pop('evaluation_seconds')
        elif name=='blind_menu_results.json':
            data.pop('source_sha256')
        else:
            for entry in data.values():
                entry.pop('elapsed_s')
        return data
    for name in ('results.json','blind_menu_results.json','upstream_benchmarks.json'):
        compare(model_output(STUDIES/study,name),model_output(local,name),name)
    return {'verified_author_benchmarks': 2, 'matched_primary_and_heldout_controls': True,
            **json.loads((local/'verification.json').read_bytes())}


def crossfloor(work, cache, options):
    name = 'crossfloor_recorded_branches'
    copies(work,[name])
    args = ['public_rebuild.py','--cache',cache,'--prerequisite-root',ROOT]
    for flag, override in options.items():
        if override is not None:
            args.extend(['--'+flag, override.resolve()])
    command(work,name,args)
    return {'reconstructed': ['screen.json','native_checks.json','odometry_results.json'],
            'source_reconstruction': str(cache/'verified')}



def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('patrol','hsr','receipts','solvers','crossfloor'))
    cli.add_argument('--work',type=Path,help='Save the reconstructed and locally derived evidence in an empty directory')
    cli.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'wsrlfu-v7')
    cli.add_argument('--asset',type=Path,help='Local copy of the versioned v7 simulated observations')
    cli.add_argument('--obchange-zip',type=Path,help='Local copy of the publisher archive')
    cli.add_argument('--workers',type=int,default=32)
    cli.add_argument('--solver-cache',type=Path,help='Upstream licensed solver checkouts and Python environments')
    cross_inputs=('grandtour-cache','dlio','spot-poses','stata-raw','go2-raw','mission-catalog')
    for flag in cross_inputs:
        cli.add_argument('--'+flag,type=Path,help='Optional predownloaded cross-floor data')
    a=cli.parse_args()
    cache=a.cache.resolve()
    if a.work:
        work=a.work.resolve()
        if work.exists() and any(work.iterdir()):cli.error('--work must be empty')
        if cache.is_relative_to(work):cli.error('Keep the persistent data cache outside the work directory')
        work.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='patrol-v8-') as temp:
        w=a.work.resolve() if a.work else Path(temp)
        if a.mode=='patrol':
            result=patrol(w,cache,a.asset)
        elif a.mode=='hsr':
            result=hsr(w,cache,a.obchange_zip)
        elif a.mode=='receipts':
            result=timed_receipts(w,cache,a.workers)
        elif a.mode=='solvers':
            result=solvers(w,cache,a.asset,a.solver_cache.resolve() if a.solver_cache else cache/'v8-solvers')
        else:
            options={flag:getattr(a,flag.replace('-','_')) for flag in cross_inputs}
            result=crossfloor(w,cache/'v8-crossfloor',options)
        report={'mode':a.mode,'status':'passed','verification':result}
        (w/'v8_verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
