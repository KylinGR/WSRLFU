"""Reproduce the real-robot headroom and threshold diagnosis, using the v3 frozen action records."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import os,subprocess,sys,shutil
ROOT=Path(__file__).resolve().parent
def main():
    for line in (ROOT/'SHA256SUMS-HEADROOM').read_text().splitlines():
        h,n=line.split('  ',1);p=ROOT/n
        if not p.resolve().is_relative_to(ROOT) or sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(n)
    with TemporaryDirectory() as tmp:
        studies=Path(tmp)/'studies'
        dst=studies/'real_route_headroom';old=studies/'active_vision_patrol'
        shutil.copytree(ROOT/'studies/real_route_headroom',dst)
        old.mkdir();source=ROOT/'studies/active_vision_patrol'
        shutil.copyfile(source/'planner.py',old/'planner.py')
        (dst/'inputs').mkdir(exist_ok=True)
        for n in ('action_statistics.json','expected_public.json','fit.json'):shutil.copyfile(source/n,dst/'inputs'/n)
        subprocess.run([sys.executable,'reproduce.py'],cwd=dst,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
if __name__=='__main__':main()
