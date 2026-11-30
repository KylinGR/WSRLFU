"""Download, verify and reproduce the time-valid Go2 inspection study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from fetch import download, install, sha

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'studies/patrol_freshness'


def inventory(require_robot, entry):
    for rel, expected in json.loads((STUDY/'lock.json').read_bytes())['files'].items():
        p=ROOT/rel
        if not p.exists() and not require_robot and rel.startswith('studies/dog_passage/vendor/'):
            continue
        if not p.is_file() or sha(p)!=expected:
            raise ValueError(f'Frozen input failed verification: {rel}')
    for rel, expected in entry['files'].items():
        if sha(ROOT/rel)!=expected:
            raise ValueError(f'Simulation record failed verification: {rel}')


def chart_native(layouts=2):
    """New simulation, with no stored motion trajectories used as inputs."""
    import numpy as np
    sys.path.insert(0,str(STUDY))
    import collect
    collect.boot()
    for i in range(layouts):
        c=collect.design('test',i);p=STUDY/'test_raw'/f'layout_{i:03}.json'
        rows=json.loads(p.read_bytes())['rows']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as traces:
            for policy in ('pass','return','selective','dependency_change'):
                row,trace=collect.robot.mission(c,policy,c['active_query'])
                if rows[policy]!=row or not np.array_equal(traces[policy],trace):
                    raise ValueError(f'Integration disagrees on layout {i}, policy {policy}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-directory',type=Path,help='Directory holding the GitHub release asset')
    p.add_argument('--release-tag',default='patrol-v2.0.0',help='Release containing the dynamic patrol data (default patrol-v2.0.0)')
    p.add_argument('--physics',action='store_true',help='Also integrate eight new Go2 missions and 32 counterfactuals')
    args=p.parse_args()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
    entry=json.loads((STUDY/'release_data.json').read_bytes());name=entry['asset']
    archive=(args.from_directory or ROOT/'.inputs')/name
    if args.from_directory is None:
        from urllib.parse import quote
        segment='download/'+quote(args.release_tag,safe='') if args.release_tag else 'latest/download'
        url=f'https://github.com/KylinGR/WSRLFU/releases/{segment}/{name}'
        download(url,archive,entry['sha256'])
    install(archive,entry)
    inventory(args.physics,entry)
    print(f"{len(entry['files'])} raw files verified.",flush=True)
    os.environ['PYTHONHASHSEED']='0'
    ref={n:(STUDY/n).read_bytes() for n in ['results.json','audit.json','physical_hashes.json','counterfactual.json']}
    sys.path.insert(0,str(STUDY))
    import collect, analyze
    # Numerical scoring checks the original frozen source and every simulation
    # input; motor weights and meshes are required only for integration.
    if not args.physics:analyze.check=lambda:inventory(False,entry)
    analyze.main()
    subprocess.run([sys.executable,'audit.py'],cwd=STUDY,check=True)
    expected=['results.json','audit.json','physical_hashes.json']
    if args.physics:
        chart_native()
        subprocess.run([sys.executable,'counterfactual.py'],cwd=STUDY,check=True)
        expected.append('counterfactual.json')
        inventory(True,entry)
        print('All eight test and 32 counterfactual native re-integrations matched.',flush=True)
    for n in expected:
        if (STUDY/n).read_bytes()!=ref[n]:raise ValueError('Changed result '+n)
        print(n,hashlib.sha256(ref[n]).hexdigest(),flush=True)
if __name__=='__main__':main()
