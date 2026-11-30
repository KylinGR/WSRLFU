"""Verify the published OS-randomized registry. With official metadata, reconstruct its exact bytes."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'studies'/'reachable_rgb_handover'


def replay(metadata=None):
    registry=STUDY/'registry.json'
    frozen=json.loads((STUDY/'freeze.json').read_bytes())
    if sha256(registry.read_bytes()).hexdigest()!=frozen['registry_sha256']:raise ValueError('Registry differs from original lock')
    saved=json.loads(registry.read_bytes())
    pool=saved['calibration']+saved['test']
    if metadata is not None:
        old=json.loads((ROOT/'studies'/'learned_view_evidence'/'registry.json').read_bytes())
        if sha256(metadata.read_bytes()).hexdigest()!=old['metadata_sha256']:raise ValueError('Unexpected Apple metadata revision')
        by={}
        with metadata.open(newline='') as src:
            for r in csv.DictReader(src):
                if r['fold']=='Training':by.setdefault(r['visit_id'],[]).append(r)
        pool=[]
        for v in old['calibration']+old['test']:
            seq=sorted(by[v['visit_id']],key=lambda row:int(row['video_id']))
            if seq[0]['video_id']!=v['video_id']:raise ValueError('Changed first-record enrollment')
            if len(seq)>1:pool.append(seq[1])
    if len(pool)!=757 or len({r['visit_id'] for r in pool})!=757:raise ValueError('Unexpected visit catalog')
    ordered=sorted(pool,key=lambda r:int(r['visit_id']))
    random.Random(int(saved['entropy'])).shuffle(ordered)
    result=dict(entropy=saved['entropy'],calibration=ordered[:378],test=ordered[378:])
    binary=(json.dumps(result,indent=2)+'\n').encode()
    if binary!=registry.read_bytes():raise ValueError('Reconstructed registry bytes do not match')
    return binary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,help='Original Apple 3dod/metadata.csv, pinned in the previous observer study')
    p.add_argument('--write-new-copy',type=Path,help='Optional, exclusive-create. Existing files are never overwritten')
    args=p.parse_args();binary=replay(args.metadata)
    if args.write_new_copy:
        with args.write_new_copy.open('xb') as f:f.write(binary)
    print(f'Registry matched: 378 calibration + 379 test visits; SHA-256 {sha256(binary).hexdigest()}')
