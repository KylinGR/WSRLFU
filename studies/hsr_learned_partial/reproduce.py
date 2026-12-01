"""Rerun from the frozen pretrained export, verify native decisions and bytewise release receipts."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual',type=Path)
    p.add_argument('--encoded',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--check-release',action='store_true')
    a=p.parse_args()
    for line in (HERE/'release.sha256').read_text().splitlines():
        digest,relative=line.split('  ',1)
        if hashlib.sha256((HERE/relative).read_bytes()).hexdigest()!=digest:
            raise ValueError('Failed release checksum: '+relative)
    if a.check_release and not a.visual:
        print('All learned-study package checksums match.')
        return
    if not (a.visual and a.encoded and a.out):
        p.error('specify --visual, --encoded and --out for a source replay')
    a.out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for script,files in [('experiment.py',['results.json']),('audit.py',['results.json','verification.json'])]:
        subprocess.run([sys.executable,str(HERE/script),str(a.visual),str(a.encoded),
                        *(str(a.out/f) for f in files)],check=True,env=env)
    for f in ('results.json','verification.json'):
        if (a.out/f).read_bytes()!=(HERE/f).read_bytes():
            raise ValueError('Source replay differs: '+f)
    print('All learned-study source results and audit receipts match byte for byte.')


if __name__=='__main__':main()
