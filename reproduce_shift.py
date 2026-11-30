"""Recover independent Go2 appearance sensitivity scores from the tag, with optional native-image and trace audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import argparse,gzip,json,os,shutil,subprocess,sys,tarfile
ROOT=Path(__file__).resolve().parent;NEW='studies/go2_rgb_shift';OLD='studies/onboard_visual_patrol_pilot'
def checksum(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def run(asset):
    for row in (ROOT/'SHA256SUMS-SHIFT').read_text().splitlines():
        h,p=row.split('  ',1);assert (ROOT/p).resolve().is_relative_to(ROOT) and checksum(ROOT/p)==h,p
    source=ROOT/NEW;manifest=json.loads(gzip.decompress((source/'native-index.json.gz').read_bytes()));desc=json.loads((source/'native-asset.json').read_bytes())
    with TemporaryDirectory() as tmp:
        work=Path(tmp)/NEW;work.mkdir(parents=True);old=Path(tmp)/OLD;old.mkdir(parents=True)
        shutil.copyfile(ROOT/OLD/'fit.json',old/'fit.json')
        for f in ('analyze.py','audit.py'):shutil.copyfile(source/f,work/f)
        with gzip.open(source/'missions.jsonl.gz','rt') as f:
            for line in f:
                path,data=json.loads(line);q=work/path
                assert q.resolve().is_relative_to(work) and sha256(data.encode()).hexdigest()==manifest[path];q.parent.mkdir(parents=True,exist_ok=True);q.write_text(data)
        if asset:
            assert checksum(asset)==desc['sha256']
            groups={}
            for k,h in manifest.items():
                if not k.endswith('.json'):groups.setdefault(h,[]).append(k)
            seen=set()
            with tarfile.open(asset,'r|gz') as archive:
                for m in archive:
                    assert m.isfile() and m.name in groups and m.name not in seen
                    b=archive.extractfile(m).read();assert sha256(b).hexdigest()==m.name
                    paths=groups[m.name];f=work/paths[0];assert f.resolve().is_relative_to(work);f.write_bytes(b)
                    for p in paths[1:]:
                        dest=work/p;assert dest.resolve().is_relative_to(work)
                        try:os.link(f,dest)
                        except OSError:shutil.copyfile(f,dest)
                    seen.add(m.name)
            assert seen==set(groups)
        for cmd,result in [('analyze.py','results.json')]+([('audit.py','audit.json')] if asset else []):
            subprocess.run([sys.executable,cmd],cwd=work,check=True,stdout=subprocess.DEVNULL,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
            assert (source/result).read_bytes()==(work/result).read_bytes(),result
        results=json.loads((work/'results.json').read_bytes())
        return dict(status='passed',jobs=sum(v['all']['counts']['assigned'] for v in results.values()),native_archive_checked=bool(asset),restored_files=len(manifest) if asset else desc['missions'],conditions={k:{s:v['all']['counts'].get(s,0) for s in ('supported','unknown','wrong','true_unsupported','motor_failure','returned')} for k,v in results.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--native-asset',type=Path);args=p.parse_args();print(json.dumps(run(args.native_asset.resolve() if args.native_asset else None),indent=2))
