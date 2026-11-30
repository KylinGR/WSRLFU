#!/usr/bin/env python3
"""Verify the anonymous temporal-object counts, or rebuild them from the authors' native archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
BASE=Path(__file__).resolve().parent
STUDY=BASE/'studies'/'temporal_object_records'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda:f.read(8<<20),b''):h.update(blk)
    return h.hexdigest()
def cmd(path,*args,python=None):
    subprocess.run([str(python or sys.executable),str(path),*map(str,args)],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
def quick(expected):
    with tempfile.TemporaryDirectory(prefix='temporal-objects-summary-') as tmp:
        path=Path(tmp)/'summary.json';cmd(STUDY/'public_numbers.py','--output',path)
        assert digest(path)==expected['science']['public_summary.json']
    print('Verified both panels, all logical completions and declared costs in the anonymous frequency tables.')
def native(tar,work,python,expected):
    source_digest=digest(tar)
    if source_digest!=expected['plain_tar_sha256']:raise ValueError('The uncompressed original tar digest differs.')
    d=work/'studies'/'temporal_object_records';prior=work/'studies'/'revisit_opportunity'
    d.mkdir(exist_ok=True,parents=True);prior.mkdir(exist_ok=True,parents=True)
    for p in STUDY.glob('*.py'):shutil.copyfile(p,d/p.name)
    support=STUDY/'native_support'
    shutil.copyfile(support/'registration.py',prior/'registration.py')
    train=work/'training-index.json';idx=work/'evaluation-index.json';geo=work/'geometry-index.json'
    with ThreadPoolExecutor(2) as pool:
        f=pool.submit(cmd,support/'observations.py',tar,train,python=python)
        cmd(support/'index_source.py',tar,idx,python=python);cmd(support/'geometry_input.py',idx,geo,python=python);f.result()
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(cmd,d/'vision.py',tar,train,python=python),pool.submit(cmd,d/'register.py',geo,tar,python=python),pool.submit(cmd,prior/'registration.py',geo,tar,prior/'registration.json',python=python)]
        for f in futures:f.result()
    cmd(d/'replay.py',tar,geo,python=python);cmd(d/'score.py',python=python);cmd(d/'verify.py',tar,geo,python=python)
    cmd(d/'public_numbers.py','--export-from',d/'decisions.json.gz','--output',d/'public_summary.json',python=python)
    checks={name:digest(d/name) for name in expected['science']}
    for name,val in checks.items():
        if val!=expected['science'][name]:raise ValueError((name,val,expected['science'][name]))
    verify=json.loads((d/'verification.json').read_text())
    out=dict(passed=True,source_tar_sha256=source_digest,source_rebuilt_science=checks,independent=verify['counts'],original_train_dwellings=4,test_dwellings=1)
    (work/'reproduction.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-tar',type=Path,help='Original uncompressed labelled RGB-D tar. Defaults to numerical verification only.');p.add_argument('--work',type=Path,help='Private native reconstruction directory.');p.add_argument('--python',type=Path,help='Python with Torch, torchvision, sklearn, OpenCV, NumPy, SciPy and Pillow installed.');a=p.parse_args();expected=json.loads((STUDY/'expected.json').read_text())
    if a.source_tar:native(a.source_tar.resolve(),(a.work or Path(tempfile.mkdtemp(prefix='temporal-objects-raw-'))).resolve(),a.python,expected)
    else:quick(expected)
