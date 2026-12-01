"""Rebuild STARBench records from the publisher and compare all seven aggregate receipts."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
AGGREGATES=('results.json','verification.json','caption_results.json','caption_verification.json',
            'source_audit.json','matched_view_results.json','matched_view_verification.json')


def check_release():
    for row in (HERE/'release.sha256').read_text().splitlines():
        digest,relative=row.split('  ',1)
        path=HERE/relative
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Published receipt failed its checksum: {relative}')
    print('All release checksums match.',flush=True)


def reproduce(work,workers,archive):
    work=work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    graph=work/'plans.json.gz'
    caption=work/'caption-plans.json.gz'
    def run(script,*args):
        subprocess.run([sys.executable,str(HERE/script),*(str(x) for x in args)],check=True)
    suffix=['--workers',workers]
    if archive is not None:
        suffix+=['--archive',archive.resolve()]
    run('prepare.py',work,*suffix)
    run('actor.py',work,graph)
    run('captions.py','seal',work,caption)
    for plan in (graph,caption):
        run('score.py','fetch',work,plan,*suffix)
    out=work/'recomputed'
    out.mkdir(exist_ok=True)
    run('score.py','score',work,graph,'--out',out/'results.json')
    run('verify.py',work,graph,out/'results.json',out/'verification.json')
    run('captions.py','score',work,caption,'--out',out/'caption_results.json')
    run('check_captions.py',work,caption,out/'caption_results.json',out/'caption_verification.json')
    run('audit_source.py',work,graph,caption,out/'source_audit.json')
    run('fixed_views.py',work,graph,caption,out/'matched_view_results.json')
    run('check_fixed.py',work,graph,caption,out/'matched_view_results.json',out/'matched_view_verification.json')
    for file in AGGREGATES:
        if (out/file).read_bytes()!=(HERE/file).read_bytes():
            raise ValueError(f'Source recomputation differs: {file}')
    print('All seven source recomputations match the release byte for byte.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path,nargs='?')
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--check-release',action='store_true',help='Verify package hashes only, without external source replay.')
    a=ap.parse_args()
    if not a.work and not a.check_release:
        ap.error('provide a work directory for source recomputation or --check-release')
    check_release()
    if a.work:
        reproduce(a.work,a.workers,a.archive)
