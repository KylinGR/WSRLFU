"""Recheck single-patrol learning and evaluation. Use --native DIR for independent full pixel and trajectory checks."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAME='logged_receipt_learning'
def same(a,b):
    if a.read_bytes()!=b.read_bytes():raise ValueError(f'Different rebuilt artifact {a.name}')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--refit',action='store_true',help='Refit both training arms separately; requires pomdp-py 1.3.5.1.')
    ap.add_argument('--native',type=Path,metavar='PARTS_DIRECTORY',help='Check all six native parts, pixels, motions and policy outcomes in an empty temporary directory.')
    a=ap.parse_args();s=ROOT/'studies'/NAME
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='single-patrol-') as n:
        root=Path(n);w=root/'studies'/NAME;shutil.copytree(s,w,ignore=shutil.ignore_patterns('raw','__pycache__'))
        for k in ('rgb_alias_option/plans.json','window_belief_search/native_audit.py'):
            dest=root/'studies'/k;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/'studies'/k,dest)
        def run(*args):subprocess.run([sys.executable,*args],cwd=w,env=env,check=True)
        for cmd in ['training_evidence.py','independent.py','offline_metrics.py']:run(cmd)
        for f in ('training_evidence.json','independent.json'):same(s/f,w/f)
        if a.refit:
            p=json.loads((w/'policy.json').read_bytes())['policies']
            for arm in ('logged','full'):
                path=root/arm;path.mkdir()
                for name in ('learning.py','fit_arm.py'):shutil.copy2(w/name,path/name)
                shutil.copy2(w/(arm+'_observations.json'),path/'observations.json')
                subprocess.run([sys.executable,path/'fit_arm.py',arm],cwd=path,env=env,check=True)
                assert json.loads((path/'models.json').read_bytes())=={k:v for k,v in p.items() if k.startswith(arm+'_')}
        if a.native:
            m=json.loads((w/'native_parts.json').read_bytes())
            for file,entry in sorted(m.items()):
                p=a.native/file;assert p.stat().st_size==entry['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
                with zipfile.ZipFile(p) as z:
                    dig=json.loads(z.read('NATIVE_SHA256.json'));assert len(dig)==entry['parts'] and set(dig)==set(z.namelist())-{'NATIVE_SHA256.json'}
                    for rel,h in dig.items():
                        f=Path(rel);assert not f.is_absolute() and f.parts[0]=='raw' and '..' not in f.parts
                        b=z.read(rel);assert hashlib.sha256(b).hexdigest()==h
                        dest=w/f;assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
            for cmd in ('assess.py','audit_study.py'):run(cmd)
            for f in ('results.json','test_observed_branches.json','native_audit.json'):same(s/f,w/f)
    print('PASS, single-patrol numerical reproduction'+(', isolated refits matched' if a.refit else '')+(', all original pixels and executed motions audited' if a.native else '')+'.')
if __name__=='__main__':main()
