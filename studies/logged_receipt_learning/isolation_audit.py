"""A clean refit with the other arm, raw files, registry, held-out data and network absent from the mount namespace."""
import argparse,hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--packages',type=Path,required=True);ap.add_argument('--solver',type=Path,required=True);args=ap.parse_args()
    fixed=json.loads((H/'policy.json').read_bytes())['policies'];out={}
    for arm in ('logged','full'):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in ('learning.py','fit_arm.py'):shutil.copyfile(H/name,d/name)
            shutil.copyfile(H/(arm+'_observations.json'),d/'observations.json')
            cmd=['bwrap','--unshare-all','--die-with-parent','--clearenv','--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--dir','/dev','--ro-bind','/dev/null','/dev/null','--ro-bind','/dev/urandom','/dev/urandom',
               '--tmpfs','/tmp','--dir','/etc','--ro-bind',str(args.packages.resolve()),'/packages','--ro-bind',str(args.solver.resolve()),'/solver','--bind',str(d),'/work',
               '--setenv','HOME','/work','--setenv','PATH','/usr/bin:/bin','--setenv','PYTHONPATH','/solver:/packages','--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1','--chdir','/work',
               '/usr/bin/python3','/work/fit_arm.py',arm]
            subprocess.run(cmd,check=True);p=d/'models.json';model=json.loads(p.read_bytes())
            assert model=={k:v for k,v in fixed.items() if k.startswith(arm+'_')}
            out[arm]=dict(files_granted=['observations.json','fit_arm.py','learning.py'],network=False,same_models=len(model),table_sha256=hashlib.sha256((d/'observations.json').read_bytes()).hexdigest())
    (H/'isolation_audit.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(out)
if __name__=='__main__':main()
