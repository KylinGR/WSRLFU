"""Verify the public robot-path study and replay its image purchases from anonymous statistics."""
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'studies/active_vision_patrol'
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
def main():
    for entry in (ROOT/'SHA256SUMS-ACTIVE').read_text().splitlines():
        h,rel=entry.split('  ',1);p=ROOT/rel
        if not p.resolve().is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError('Release file mismatch: '+rel)
    lock=json.loads((STUDY/'lock.json').read_bytes())
    for rel,h in lock['files'].items():
        if rel=='studies/active_vision_patrol/geometry.json':continue
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:
            raise ValueError('Original frozen source mismatch: '+rel)
    sys.path.insert(0,str(STUDY))
    import replay_public
    print(json.dumps(replay_public.run(),indent=2))
if __name__=='__main__':main()
