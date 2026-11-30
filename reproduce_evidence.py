"""Recompute and compare the published evidence studies on a clean working copy."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT/'SHA256SUMS-EVIDENCE'
PARTS=('theory','arkit','robothome')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def manifest():
    files=[]
    for line in MANIFEST.read_text().splitlines():
        expected,name=line.split('  ',1)
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file() or digest(path)!=expected:
            raise RuntimeError(f'Changed or missing release member {name}')
        files.append(Path(name))
    return files


def run(cwd,*args):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    proc=subprocess.run([sys.executable,*map(str,args)],cwd=cwd,env=env,text=True,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f'{args[0]} failed in {cwd.name}\n{proc.stdout}')
    return proc.stdout


def compare(ref,got):
    if ref.suffix=='.gz':
        equal=gzip.decompress(ref.read_bytes())==gzip.decompress(got.read_bytes())
    elif ref.suffix=='.json':
        equal=json.loads(ref.read_bytes())==json.loads(got.read_bytes())
    else:
        equal=ref.read_bytes()==got.read_bytes()
    if not equal:raise RuntimeError(f'Recomputed output differs: {got.name}')


def fresh_outputs(study,names):
    for n in names:
        (study/n).unlink(missing_ok=True)


def verify_outputs(study,names):
    for n in names: compare(ROOT/'studies'/study.name/n,study/n)


def execute(work,part,files):
    selected=PARTS if part=='all' else (part,)
    required=set()
    groups={'theory':{'provenance_risk'},'arkit':{'provenance_risk','mobile_view_risk'},
            'robothome':{'robot_home_rgb'}}
    for name in selected:required.update(groups[name])
    for rel in files:
        if len(rel.parts)!=3 or rel.parts[0]!='studies' or rel.parts[1] not in required: continue
        dest=work/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/rel,dest)
    studies=work/'studies'
    t=studies/'provenance_risk'; a=studies/'mobile_view_risk'
    r=studies/'robot_home_rgb'
    if 'theory' in selected:
        names=('results.json','frontier_results.json')
        fresh_outputs(t,names)
        run(t,'synthetic.py'); run(t,'frontier.py')
        verify_outputs(t,names)
        print('Theory: exhaustive rank, switching-witness and 80,000 subset-prefix controls matched.',flush=True)
    if 'arkit' in selected:
        names=('evaluation.json','decisions.jsonl.gz','visit_scores.json','prefix_audit.json','catalog_randomization.json')
        fresh_outputs(a,names)
        run(a,'freeze.py','verify')
        run(a,'evaluate.py','--self-test','visit_records.jsonl','--out','.')
        run(a,t/'arkit_audit.py','visit_records.jsonl','.')
        run(a,t/'catalog_randomization.py','visit_scores.json','catalog_randomization.json')
        verify_outputs(a,names)
        print('ARKitScenes Validation: 182 visits, 546 entrance scores and 27 held-out family counts matched.',flush=True)
    if 'robothome' in selected:
        print(run(r,'replay_statistics.py').strip(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',nargs='?',default='all',choices=('all',*PARTS,'verify','learned','freshness'))
    p.add_argument('--output',type=Path,help='Create this new directory and retain fresh results there')
    p.add_argument('--from-directory',type=Path,help='Forward a local assets directory to the separate freshness study')
    args=p.parse_args()
    files=manifest()
    if args.study=='verify':
        print(f'Verified {len(files)} evidence release files');return
    if args.study=='learned':
        entry=ROOT/'reproduce_learned.py'
        if not entry.is_file():p.error('Install the optional learned observer extension in this directory first')
        if args.from_directory:p.error('--from-directory applies to freshness')
        call=[sys.executable,str(entry)]
        if args.output:
            args.output.mkdir(parents=True,exist_ok=False)
            call+=['--json',str(args.output.resolve()/'learned_summary.json')]
        subprocess.run(call,cwd=ROOT,check=True);return
    if args.study=='freshness':
        entry=ROOT/'reproduce_freshness.py'
        if not entry.is_file():p.error('Install the optional patrol freshness extension in this directory first')
        if args.output:p.error('Use the separate freshness entry for its local outputs')
        call=[sys.executable,str(entry)]
        if args.from_directory:call+=['--from-directory',str(args.from_directory.resolve())]
        subprocess.run(call,cwd=ROOT,check=True);return
    if args.from_directory:p.error('--from-directory applies to freshness')
    if args.output:
        work=args.output.resolve()
        work.mkdir(parents=True,exist_ok=False)
        execute(work,args.study,files)
        print(f'Recomputed files in {work}')
    else:
        with TemporaryDirectory(prefix='patrol-evidence-') as tmp:
            execute(Path(tmp),args.study,files)


if __name__=='__main__':
    main()
