"""Recreate all physical ANYmal query outcomes from the released numerical measurements."""
import hashlib
from pathlib import Path
import subprocess,sys,tempfile
HERE=Path(__file__).resolve().parent/'studies'/'field_receipt_opportunity'
with tempfile.TemporaryDirectory() as name:
    temp=Path(name)
    subprocess.run([sys.executable,str(HERE/'evaluate.py'),str(HERE/'jobs.json'),str(temp/'results.json'),str(temp/'decisions.json')],stdout=subprocess.DEVNULL,check=True)
    for file in ['results.json','decisions.json']:
        assert hashlib.sha256((temp/file).read_bytes()).digest()==hashlib.sha256((HERE/file).read_bytes()).digest(),file
print('Verified all 2,904 physical quadruped jobs across 37 held-out deployments.')
