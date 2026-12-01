"""Rebuild the permissioned HSR reader and cross-date identity studies from ObChange."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
URL = 'https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/ObChange.zip/content'
SOURCE_BYTES = 1054606853
SOURCE_SHA = 'f01f53be4b63dabf5986c15ce626079a20ec9fef00f44f1ac512098dcbad7346'
V8_VISUAL_SHA = 'a598a1875f220f6a6b9e3ffd9af92521386f4cc7ec59f808960addf9d84cf419'
CASE_SHA = 'be3449084b69c3831eb0991103637a7b05a960ddb853949c5811049fb4758430'
CLOSED = 'hsr_closed_loop_reader'
IDENTITY = 'hsr_committed_identity'
VISUAL = 'hsr_visual_witness'
MEMORY = 'hsr_semantic_memory'
SOURCE = 'obchange_reopened_positions'
FOLLOWUP = 'hsr_followup_cost'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def check(path, expected):
    got = digest(path)
    if got != expected:
        raise ValueError(f'{path.name}: expected {expected}, got {got}')
    return got


def manifest():
    listed = {}
    for line in (ROOT / 'HSR_READ_WRITE_FILES.sha256').read_text().splitlines():
        sha, name = line.split('  ', 1)
        path = ROOT / name
        if name in listed or ROOT not in path.resolve().parents:
            raise ValueError(f'invalid package member: {name}')
        listed[name] = check(path, sha)
    return listed


def source(cache, explicit):
    def validate(path):
        if path.stat().st_size != SOURCE_BYTES:
            raise ValueError('The ObChange file size differs from the publisher record')
        check(path, SOURCE_SHA)
        return path
    if explicit is not None:
        return validate(explicit.resolve())
    cache.mkdir(parents=True, exist_ok=True)
    arc = cache / 'ObChange.zip'
    if arc.exists():
        return validate(arc)
    temporary = cache / 'ObChange.zip.part'
    subprocess.run(['curl', '-q', '--fail', '--location', '--retry', '4', '--retry-all-errors',
                    '--continue-at', '-', '--output', str(temporary), URL], check=True)
    validate(temporary)
    temporary.replace(arc)
    return arc


def run(work, arc, listed):
    studies = work / 'studies'
    visual = work / 'visual'
    closed = work / 'closed'
    identity = work / 'identity'
    followup = work / 'followup'
    scratch = work / 'audit-scratch'
    for path in (visual, closed, identity, followup, scratch):
        path.mkdir()
    for name in listed:
        path = Path(name)
        if path.parts[0] == 'studies' and path.suffix in ('.py', '.md'):
            out = work / path
            out.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / path, out)

    def execute(study, script, *args):
        path = studies / study / script
        print(f'Running {study}/{script}', flush=True)
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(work / 'matplotlib'))
        subprocess.run([sys.executable, path, *args], cwd=path.parent, env=env, check=True)

    def compare(path, study, name):
        return check(path, listed[f'studies/{study}/{name}'])

    execute(SOURCE, 'extract.py', arc)
    execute(MEMORY, 'run.py')
    annotated = studies / MEMORY / 'traces.json.gz'
    expected = json.loads((ROOT / 'studies' / CLOSED / 'results.json').read_bytes())
    check(annotated, expected['prior_reference_trace_sha256'])
    observed = studies / SOURCE / 'observations.json'
    execute(FOLLOWUP, 'followup.py', arc, observed, annotated, followup / 'results.json')
    followup_hash = compare(followup / 'results.json', FOLLOWUP, 'results.json')
    execute(FOLLOWUP, 'verify.py', arc, observed, annotated, followup / 'results.json', followup / 'verification.json')
    followup_check = compare(followup / 'verification.json', FOLLOWUP, 'verification.json')
    geom = visual / 'current_geometry'
    candidates = visual / 'candidates'
    ranks = visual / 'blind_rankings'
    execute(VISUAL, 'access.py', arc, visual)
    execute(VISUAL, 'geometry.py', geom, candidates)
    execute(VISUAL, 'rank.py', visual / 'dispatch', candidates, visual / 'library', ranks)
    execute(VISUAL, 'decide.py', ranks, visual / 'evaluation', candidates, visual / 'sealed_decisions')
    execute(VISUAL, 'evaluate.py', visual, visual / 'results.json')
    visual_hash = check(visual / 'results.json', V8_VISUAL_SHA)
    # Only the pre-existing cutoff table is made available in the actor's module directory.
    visual_summary = json.loads((visual / 'results.json').read_bytes())
    (studies / VISUAL / 'results.json').write_text(json.dumps(
        {'calibration_cutoffs': visual_summary['calibration_cutoffs']}, sort_keys=True) + '\n')
    execute(CLOSED, 'broker.py', arc, closed, geom)
    execute(CLOSED, 'replay.py', closed, visual, geom)
    trace = closed / 'traces.json.gz'
    closed_hash = check(trace, expected['source_trace_sha256'])
    action = identity / 'traces.json.gz'
    execute(IDENTITY, 'study.py', 'acquire', closed, visual, geom, trace, action)
    identity_expected = json.loads((ROOT / 'studies' / IDENTITY / 'results.json').read_bytes())
    identity_hash = check(action, identity_expected['trace_sha256'])
    execute(CLOSED, 'score.py', trace, visual, annotated, closed / 'results.json')
    closed_score = compare(closed / 'results.json', CLOSED, 'results.json')
    execute(CLOSED, 'source_costs.py', arc, trace, closed / 'source_costs.json')
    costs_hash = compare(closed / 'source_costs.json', CLOSED, 'source_costs.json')
    execute(CLOSED, 'case_baseball.py', trace, visual, closed / 'case_baseball.json')
    check(closed / 'case_baseball.json', CASE_SHA)
    execute(IDENTITY, 'study.py', 'evaluate', action, visual, identity / 'results.json')
    identity_score = compare(identity / 'results.json', IDENTITY, 'results.json')
    execute(CLOSED, 'audit_independent.py', '--archive', arc, '--work', closed, '--trace', trace,
            '--visual', visual, '--summary', closed / 'results.json', '--scratch', scratch,
            '--output', closed / 'verification.json')
    audit_hash = compare(closed / 'verification.json', CLOSED, 'verification.json')
    audit = json.loads((closed / 'verification.json').read_bytes())
    return {
        'status': 'passed',
        'standing_order_results_sha256': followup_hash,
        'standing_order_independent_verification_sha256': followup_check,
        'visual_calibration_and_scoring_sha256': visual_hash,
        'closed_loop_trace_sha256': closed_hash,
        'closed_loop_scoring_sha256': closed_score,
        'closed_loop_independent_audit_sha256': audit_hash,
        'identity_trace_sha256': identity_hash,
        'identity_scoring_sha256': identity_score,
        'source_costs_sha256': costs_hash,
        'closed_policy_episodes': audit['runs'],
        'closed_single_write_interventions': audit['interventions'],
        'independent_replay': audit['replayed'],
        'original_mask_aggregate_checks': audit['primary_result_fields_identical'],
        'actor_file_access_validation': audit['physical_isolation'],
        'identity_policy_episodes': 110,
        'identity_prior_controls_identical': 55,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('all', 'verify'), nargs='?', default='all')
    parser.add_argument('--work', type=Path, help='Keep reconstructions in this empty directory')
    parser.add_argument('--obchange-zip', type=Path, help='Use a predownloaded official ObChange.zip')
    parser.add_argument('--cache', type=Path, default=Path.home()/'.cache'/'wsrlfu-hsr')
    args = parser.parse_args()
    listed = manifest()
    if args.mode == 'verify':
        print(f'Checked {len(listed)} packaged files against SHA-256.')
        return
    if sys.flags.optimize:
        parser.error('Run standard Python with assertions enabled.')
    cache = args.cache.resolve()
    if args.work:
        work = args.work.resolve()
        work.mkdir(exist_ok=True, parents=True)
        if any(work.iterdir()) or work == cache or work in cache.parents:
            parser.error('--work must be empty and separate from the data cache')
    arc = source(cache, args.obchange_zip)
    with tempfile.TemporaryDirectory(prefix='hsr-read-write-') as temp:
        work = args.work.resolve() if args.work else Path(temp)
        summary = run(work, arc, listed)
        text = json.dumps(summary, sort_keys=True, indent=2) + '\n'
        (work / 'verification.json').write_text(text)
        print(text)


if __name__ == '__main__':
    main()
