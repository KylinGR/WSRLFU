"""Reproduce the three observation-model diagnostics in new temporary files."""
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / 'studies'
WINDOW = STUDIES / 'window_belief_search'


def check(actual, reference):
    a = hashlib.sha256(actual.read_bytes()).digest()
    b = hashlib.sha256(reference.read_bytes()).digest()
    if a != b:
        raise RuntimeError(f'Numerical mismatch: {reference}')
    print('Verified', reference.relative_to(ROOT))


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True, stdout=subprocess.DEVNULL)


def main():
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        heldout = tmp / 'test_records.json'
        heldout.write_bytes(gzip.decompress((WINDOW / 'public' / 'test_records.json.gz').read_bytes()))
        room = STUDIES / 'robot_range_scout'
        run(room / 'evaluate.py', '--trials', room / 'measurements.json', '--result', tmp / 'r', '--decisions', tmp / 'd')
        check(tmp / 'r', room / 'results.json')
        check(tmp / 'd', room / 'decisions.json')
        noise = STUDIES / 'preview_reliability'
        for label in ['fit', 'test']:
            args = ['--fit', WINDOW / 'fit_records.json', '--out', tmp / 'r']
            if label == 'test':
                args.extend(['--test', heldout])
            run(noise / 'sensitivity.py', *args)
            check(tmp / 'r', noise / ('results.json' if label == 'test' else 'calibrated.json'))
        cnn = STUDIES / 'visual_receipt_prediction'
        run(cnn / 'model.py', WINDOW / 'fit_records.json', cnn / 'fit.npz', heldout, cnn / 'test.npz', tmp / 'r')
        check(tmp / 'r',cnn / 'test_results.json')
        confirm = tmp / 'confirm.json'
        confirm.write_bytes(gzip.decompress((STUDIES / 'window_image_confirmation' / 'public' / 'records.json.gz').read_bytes()))
        run(noise / 'sensitivity.py', '--fit', WINDOW / 'fit_records.json', '--test', confirm, '--out', tmp / 'r')
        check(tmp / 'r',noise / 'results480.json')
        run(cnn / 'model.py', WINDOW / 'fit_records.json', cnn / 'fit.npz', confirm, cnn / 'confirmation.npz', tmp / 'r')
        check(tmp / 'r', cnn / 'confirmation.json')
        mandatory = STUDIES / 'required_declaration'
        for bank, result in [(heldout, 'results72.json'), (confirm, 'results480.json')]:
            run(mandatory / 'evaluate.py', WINDOW / 'fit_records.json', bank, tmp / 'r')
            check(tmp / 'r', mandatory / result)



if __name__ == '__main__':
    main()
