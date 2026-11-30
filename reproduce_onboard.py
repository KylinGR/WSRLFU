"""Restore all original numerical receipts and optional native files, then recompute published outputs in an isolated temporary directory."""
import argparse,gzip,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STUDIES=('onboard_visual_patrol_pilot','onboard_temporal_orders')
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def safe(key):
    p=Path(key)
    if p.is_absolute() or '..' in p.parts:raise ValueError(key)
    return p
def restore(tmp,manifest,raw):
    with gzip.open(ROOT/'data/onboard-missions.jsonl.gz','rt') as f:
        for line in f:
            k,v=json.loads(line);path=tmp/safe(k);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(v)
            if digest(path)!=manifest[k]:raise ValueError(k)
    if raw is None:return
    desc=json.loads((ROOT/'data/onboard-native-asset.json').read_text())
    if digest(raw)!=desc['sha256']:raise ValueError('Native asset digest mismatch')
    reverse={}
    for k,value in manifest.items():
        if not k.endswith('.json'):reverse.setdefault(value,[]).append(k)
    with tarfile.open(raw,'r|gz') as archive:
        seen=set()
        for m in archive:
            if not m.isfile() or m.name not in reverse or m.name in seen:raise ValueError(m.name)
            buf=archive.extractfile(m).read()
            if hashlib.sha256(buf).hexdigest()!=m.name:raise ValueError(m.name)
            paths=reverse[m.name]
            original=tmp/safe(paths[0]);original.parent.mkdir(parents=True,exist_ok=True);original.write_bytes(buf)
            for key in paths[1:]:
                link=tmp/safe(key);link.parent.mkdir(parents=True,exist_ok=True)
                try:os.link(original,link)
                except OSError:shutil.copyfile(original,link)
            seen.add(m.name)
        if seen!=set(reverse):raise ValueError('Incomplete native input')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--native-asset',type=Path,help='Optional externally supplied raw-frame and motion archive');ap.add_argument('--keep',type=Path,help='Create this new directory and retain the expanded input tree');args=ap.parse_args()
    packed=ROOT/'data/onboard-file-index.json.gz'
    manifest=json.loads(gzip.decompress(packed.read_bytes()))
    with tempfile.TemporaryDirectory() as scratch:
        tmp=args.keep.resolve() if args.keep else Path(scratch)
        if args.keep:tmp.mkdir(parents=True,exist_ok=False)
        for n in STUDIES:
            dst=tmp/'studies'/n;src=ROOT/'studies'/n;dst.mkdir(parents=True)
            for item in src.iterdir():
                if item.is_file():shutil.copyfile(item,dst/item.name)
        restore(tmp,manifest,args.native_asset)
        commands={STUDIES[0]:[('fitted.py','fit.json'),('analyze.py','results.json')],STUDIES[1]:[('check_logic.py','logic_audit.json'),('analyze.py','results.json'),('paired_baselines.py','paired_baselines.json'),('alignment_summary.py','alignment_summary.json')]}
        if args.native_asset:
            commands[STUDIES[0]].append(('audit.py','audit.json'));commands[STUDIES[1]].append(('temporal_audit.py','audit.json'))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for study,steps in commands.items():
            folder=tmp/'studies'/study
            for script,output in steps:
                expected=(ROOT/'studies'/study/output).read_bytes()
                subprocess.run([sys.executable,script],cwd=folder,check=True,env=env)
                if expected!=(folder/output).read_bytes():raise ValueError('Different output '+str(folder.name)+'/'+output)
                print(study,output,hashlib.sha256(expected).hexdigest(),flush=True)
        if args.keep:
            for path in json.loads((tmp/'studies/onboard_temporal_orders/lock.json').read_text())['files']:
                src=ROOT/path;dest=tmp/path
                if src.exists() and not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
            for fname in ('fetch_onboard_robot.py',):
                if (ROOT/fname).exists():shutil.copyfile(ROOT/fname,tmp/fname)
        print('All requested registered comparisons matched.',flush=True)
if __name__=='__main__':main()
