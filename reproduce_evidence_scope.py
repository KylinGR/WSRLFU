"""Reproduce the persistent receiver and the two real HSR object-memory studies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from reproduce_what_can_wait import ROOT, STUDIES, command, compare, copies, digest, verify_output

HSR_DATA = 'https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/ObChange.zip/content'
HSR_SIZE = 1054606853
HSR_MD5 = '76b5f6e899fe30d2d7830507e6d05410'


def validate_archive(path):
    if path.stat().st_size != HSR_SIZE:
        raise ValueError('ObChange.zip length differs from the publisher record')
    checksum = md5()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b''):
            checksum.update(block)
    if checksum.hexdigest() != HSR_MD5:
        raise ValueError('ObChange.zip differs from the TU Wien publisher checksum')


def archive_path(cache, explicit_path):
    if explicit_path:
        archive = explicit_path.resolve()
        validate_archive(archive)
        return archive
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'ObChange.zip'
    if archive.exists():
        validate_archive(archive)
        return archive
    partial = cache / 'ObChange.zip.part'
    subprocess.run(['curl', '-q', '-fL', '--retry', '4', '--retry-all-errors', '--continue-at', '-',
                    '--output', str(partial), HSR_DATA], check=True)
    validate_archive(partial)
    partial.replace(archive)
    return archive


def evaluate_receiver(work, cache, workers):
    source = 'registered_ray_patrol'
    study = 'shared_rate_two_station'
    copies(work, [study, 'two_station_disclosure', source])
    original = cache / 'analysis' / 'studies' / source / 'measurements.json'
    expected = json.loads((STUDIES / source / 'expected.json').read_bytes())['outputs']['measurements.json']
    if not original.is_file() or digest(original) != expected:
        subprocess.run([sys.executable, str(ROOT / 'reproduce_registered.py'), '--cache', str(cache),
                        '--workers', str(workers), '--skip-depth-figure'], check=True)
    if digest(original) != expected:
        raise ValueError('The inputs reconstructed from the original laser recordings differ')
    shutil.copy2(original, work / 'studies' / source / original.name)
    path = work / 'studies' / study
    for name in ('fit.json', 'frozen.json', 'results.json', 'audit.json'):
        (path / name).unlink(missing_ok=True)
    command(work, study, ['run.py', 'fit'])
    for name in ('fit.json', 'frozen.json'):
        verify_output(study, work, name)
    command(work, study, ['run.py', 'test'])
    verify_output(study, work, 'results.json')
    command(work, study, ['verify.py'])
    verify_output(study, work, 'audit.json')
    return json.loads((path / 'audit.json').read_bytes())


def evaluate_objects(work, archive):
    source = 'obchange_reopened_positions'
    spatial = 'hsr_scope_of_location'
    memory = 'hsr_semantic_memory'
    copies(work, [source, spatial, memory])
    command(work, source, ['extract.py', archive])
    command(work, source, ['replay.py'])
    (work / 'studies' / spatial / 'verification.json').unlink(missing_ok=True)
    command(work, spatial, ['evaluate.py', archive])
    command(work, spatial, ['audit.py', archive])
    verify_output(spatial, work, 'verification.json')
    detail = json.loads((work / 'studies' / spatial / 'results.json').read_bytes())
    detail.pop('records')
    compare(json.loads((STUDIES / spatial / 'public_summary.json').read_bytes()),
            detail, 'location-scope public summary')
    for name in ('verification.json', 'public_summary.json'):
        (work / 'studies' / memory / name).unlink(missing_ok=True)
    command(work, memory, ['run.py'])
    command(work, memory, ['verify.py', archive])
    verify_output(memory, work, 'verification.json')
    verify_output(memory, work, 'public_summary.json')
    return {'location': json.loads((work / 'studies' / spatial / 'verification.json').read_bytes()),
            'memory': json.loads((work / 'studies' / memory / 'verification.json').read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('all', 'hsr', 'receiver'), default='all')
    parser.add_argument('--cache', type=Path, default=Path.home() / '.cache' / 'wsrlfu-v7',
                        help='Cache for author-supplied files and OpenLORIS reconstructions')
    parser.add_argument('--obchange-zip', type=Path, help='Use an existing complete publisher archive')
    parser.add_argument('--work', type=Path, help='Keep locally reconstructed data in this empty directory')
    parser.add_argument('--workers', type=int, default=32, help='Parallel OpenLORIS source ranges')
    args = parser.parse_args()
    cache = args.cache.resolve()
    if args.work:
        work = args.work.resolve()
        if work.is_dir() and any(work.iterdir()):
            parser.error('--work must be empty')
        if cache.is_relative_to(work):
            parser.error('Keep the persistent cache outside the work directory')
        work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='wsrlfu-v71-') as tmp:
        work = args.work.resolve() if args.work else Path(tmp)
        with ThreadPoolExecutor(2) as pool:
            jobs = {}
            if args.mode in ('all', 'receiver'):
                jobs['receiver'] = pool.submit(evaluate_receiver, work, cache, args.workers)
            if args.mode in ('all', 'hsr'):
                archive = archive_path(cache, args.obchange_zip)
                jobs['hsr'] = pool.submit(evaluate_objects, work, archive)
            checks = {label: job.result() for label, job in jobs.items()}
        checks['status'] = 'passed'
        output = json.dumps(checks, indent=2) + '\n'
        (work / 'v71_verification.json').write_text(output)
        print(output)


if __name__ == '__main__':
    main()
