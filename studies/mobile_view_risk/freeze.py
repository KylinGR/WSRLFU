"""Timestamp and verify the prospective source and analysis bundle."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'lock.json'
FILES = ('registry.json', 'source.py', 'reference.py', 'vision.py', 'evaluate.py',
         'ACQUISITION_PROTOCOL.md', 'EVALUATION_PROTOCOL.md', 'reference_audit.py',
         '../provenance_risk/risk.py', 'freeze.py')


def hashes():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}


def verify():
    saved = json.loads(LOCK.read_bytes())
    if hashes() != saved['sha256']:
        raise ValueError('Prospective analysis source differs from its registration')


def lock():
    registry = json.loads((ROOT / 'registry.json').read_bytes())
    formal = registry['calibration'] + registry['test']
    assert len(registry['calibration']) == len(registry['test']) == 91
    assert len(set(v['visit_id'] for v in formal)) == 182
    raw = Path(os.environ.get('MOBILE_RISK_FRAMES', '/tmp/semantic-arkit-frames'))
    zips = Path(os.environ.get('MOBILE_RISK_ARCHIVES', '/tmp/semantic-arkit-data'))
    out = Path(os.environ.get('MOBILE_RISK_OUTPUT', '/tmp/semantic-arkit-outputs'))
    for v in formal:
        vid = v['video_id']
        if (raw / vid).exists() or (zips / (vid + '.zip')).exists() or any(out.glob(vid + '.*')):
            raise ValueError('An evaluation/calibration source was already present')
    with LOCK.open('x') as f:
        json.dump({'time_utc': datetime.now(timezone.utc).isoformat(), 'sha256': hashes(),
                   'formal_visits_available_locally_at_registration': 0}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('lock', 'verify'))
    args = parser.parse_args()
    if args.action == 'lock':
        lock()
    verify()
    print('Verified', sha256(LOCK.read_bytes()).hexdigest())
