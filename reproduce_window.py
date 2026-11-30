"""Offline reproduction of registered receipt-level results. Optionally retain and audit the original native exposures and motions."""
import argparse,gzip,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STUDY=Path('studies/transfer_window')
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def path(plain):
    rel=Path(plain)
    if rel.is_absolute() or '..' in rel.parts:raise ValueError(plain)
    return rel
def compare(tmp,script,args,key):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    subprocess.run([sys.executable,script,*args],cwd=tmp/STUDY,check=True,env=env)
    q=tmp/STUDY/key
    if q.read_bytes()!=(ROOT/STUDY/key).read_bytes():raise ValueError(f'Recomputed output disagrees: {key}')
    print(key,sha(q),flush=True)
def materialize(src,tmp,manifest,fit):
    with gzip.open(src,'rt') as f:
        for line in f:
            rel,raw=json.loads(line)
            if ('/fit_raw/' in rel)!=fit:continue
            q=tmp/path(rel);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(raw.encode())
            if sha(q)!=manifest[rel]:raise ValueError(rel)
def unpack(a,tmp,keys):
    reverse={}
    for n,h in keys.items():
        if not n.endswith('.json'):reverse.setdefault(h,[]).append(n)
    seen=set()
    with tarfile.open(a,'r|gz') as tf:
        for m in tf:
            if not m.isfile() or m.name not in reverse or m.name in seen:raise ValueError(m.name)
            b=tf.extractfile(m).read()
            if hashlib.sha256(b).hexdigest()!=m.name:raise ValueError(m.name)
            refs=reverse[m.name];target=tmp/path(refs[0]);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
            for n in refs[1:]:
                q=tmp/path(n);q.parent.mkdir(parents=True,exist_ok=True)
                try:os.link(target,q)
                except OSError:shutil.copyfile(target,q)
            seen.add(m.name)
    if seen!=set(reverse):raise ValueError('incomplete native input')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--native-asset',type=Path);ap.add_argument('--keep',type=Path);a=ap.parse_args()
    bundle=ROOT/STUDY/'public';index=json.loads(gzip.decompress((bundle/'inventory.json.gz').read_bytes()))
    with tempfile.TemporaryDirectory() as temp:
        tmp=a.keep.resolve() if a.keep else Path(temp)
        if a.keep:tmp.mkdir(parents=True,exist_ok=False)
        q=tmp/STUDY;q.mkdir(parents=True)
        for p in (ROOT/STUDY).iterdir():
            if p.is_file():shutil.copyfile(p,q/p.name)
        materialize(bundle/'assignments.jsonl.gz',tmp,index,True)
        compare(tmp,'analyze.py',['fit'],'bank.json')
        materialize(bundle/'assignments.jsonl.gz',tmp,index,False)
        compare(tmp,'analyze.py',['test'],'results.json')
        compare(tmp,'sensitivity.py',[],'price_sensitivity.json')
        if a.native_asset:
            if sha(a.native_asset)!=json.loads((bundle/'asset.json').read_bytes())['sha256']:raise ValueError('wrong native archive')
            unpack(a.native_asset,tmp,index)
            compare(tmp,'native_audit.py',[],'audit.json')
        if a.keep:
            for n in json.loads((q/'lock.json').read_bytes())['sources']:
                if (tmp/n).exists() or not (ROOT/n).is_file():continue
                (tmp/n).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,tmp/n)
            fetch=ROOT/'fetch_onboard_robot.py'
            if fetch.is_file():shutil.copyfile(fetch,tmp/fetch.name)
        print('All requested handover outputs reproduced.',flush=True)
if __name__=='__main__':main()
