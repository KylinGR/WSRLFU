"""Restore and score both original simulated Go2 policies from their public sensor records."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SHIFT = HERE.parent / 'go2_rgb_shift'
RELEASE_URL = 'https://github.com/KylinGR/WSRLFU/releases/download'
CURRENT_RECORD = re.compile(r'(?:00[0-9]|01[0-9]|02[0-3])/w[0-3]/t[01]/(?:mission\.json|(?:balcony|historical|dock_return)\.png)')


def digest(path):
    with path.open('rb') as inp:
        return hashlib.sha256(inp.read()).hexdigest()


def source(cache, supplied, release, description):
    filename = description['filename']
    path = supplied or cache / filename
    if not path.exists() and supplied is None:
        cache.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=cache, prefix=filename, suffix='.part', delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--silent',
                            '--show-error', '--output', str(partial), f'{RELEASE_URL}/{release}/{filename}'], check=True)
            if digest(partial) != description['sha256']:
                raise ValueError(f'Download checksum mismatch for {filename}')
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    if path.stat().st_size != description['bytes'] or digest(path) != description['sha256']:
        raise ValueError(f'Unexpected release asset {path}')
    return path


def restore_base(out, archive):
    members = json.loads(gzip.decompress((SHIFT / 'native-index.json.gz').read_bytes()))
    base = out.resolve()
    groups = defaultdict(list)
    for relpath, expected in members.items():
        dest = (out / relpath).resolve()
        if not dest.is_relative_to(base) or not relpath.startswith('test_raw/'):
            raise ValueError(f'Invalid original path {relpath}')
        if dest.suffix != '.json':
            groups[expected].append(dest)
    missions = set()
    with gzip.open(SHIFT / 'missions.jsonl.gz', 'rt') as inp:
        for line in inp:
            relpath, content = json.loads(line)
            if relpath in missions or hashlib.sha256(content.encode()).hexdigest() != members[relpath]:
                raise ValueError(f'Invalid original mission {relpath}')
            dest = out / relpath
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content.encode())
            missions.add(relpath)
    if missions != {key for key in members if key.endswith('.json')}:
        raise ValueError('Original mission set mismatch')
    seen = set()
    with tarfile.open(archive, 'r|gz') as inp:
        for member in inp:
            if not member.isfile() or member.name not in groups or member.name in seen:
                raise ValueError(f'Unexpected original blob {member.name}')
            data = inp.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != member.name:
                raise ValueError(f'Invalid original blob {member.name}')
            for dest in groups[member.name]:
                dest.write_bytes(data)
            seen.add(member.name)
    if seen != groups.keys():
        raise ValueError('Missing original blobs')
    return out / 'test_raw'


def restore_current(out, archive, description):
    with ZipFile(archive) as inp:
        files = inp.namelist()
        if len(set(files)) != len(files) or any(not CURRENT_RECORD.fullmatch(name) for name in files):
            raise ValueError('Unexpected current-first archive entries')
        counts = [sum(name.endswith(ext) for name in files) for ext in ('.json', '.png')]
        if counts != [description['mission_records'], description['onboard_images']]:
            raise ValueError('Incomplete current-first assets')
        for name in files:
            dest = out / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(inp.read(name))
    return out


def main(args):
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if any(work.iterdir()):
        raise ValueError('Choose an empty work directory')
    shift = json.loads((SHIFT / 'native-asset.json').read_bytes())
    current = json.loads((HERE / 'native_asset.json').read_bytes())
    base_asset = source(args.cache, args.base_asset, 'patrol-v4.0.0', shift)
    current_asset = source(args.cache, args.current_asset, current['release'], current)
    baseline = restore_base(work / 'original', base_asset)
    comparison = restore_current(work / 'current', current_asset, current)
    outputs = {}
    for script, name, inputs in [('evaluate.py', 'results.json', [baseline]),
                                 ('comparative.py', 'current_first_results.json', [baseline, comparison, work / 'results.json']),
                                 ('independent_check.py', 'independent_verification.json', [baseline, comparison])]:
        out = work / name
        subprocess.run([sys.executable, str(HERE / script), *map(str, inputs), str(out)], check=True,
                       env={**os.environ, 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
        if out.read_bytes() != (HERE / name).read_bytes():
            raise ValueError(f'Different rebuilt aggregate {name}')
        outputs[name] = digest(out)
    (work / 'verification.json').write_text(json.dumps(outputs, indent=2) + '\n')
    print('Verified 768 original missions and 192 newly integrated current-first missions.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path.home() / '.cache' / 'wsrlfu-go2')
    p.add_argument('--base-asset', type=Path)
    p.add_argument('--current-asset', type=Path)
    if sys.flags.optimize:
        p.error('Verification requires Python assertions')
    main(p.parse_args())
