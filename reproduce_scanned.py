"""Reproduce the paired natural-scan action experiment using the public v5 numerical input."""
import hashlib,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    for entry in (ROOT/'SHA256SUMS-SCANNED').read_text().splitlines():
        h,name=entry.split('  ',1);dest=(ROOT/name).resolve()
        if not dest.is_relative_to(ROOT) or hashlib.sha256(dest.read_bytes()).hexdigest()!=h:raise ValueError(name)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for name in ('offline.py','offline_ceiling.py'):
        subprocess.run([sys.executable,str(ROOT/'studies/scanned_inspection'/name)],check=True,env=env)
if __name__=='__main__':main()
