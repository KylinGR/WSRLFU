"""Freeze new code, actual dependencies and previous reader before collecting the 80 layouts."""
from pathlib import Path
import datetime, hashlib, json
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
LOCK=HERE/'lock.json'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    for path,digest in json.loads(LOCK.read_text())['files'].items():
        if sha(BASE/path)!=digest:
            raise RuntimeError(path)
if __name__=='__main__':
    if not LOCK.is_file():
        assert not (HERE/'test_raw').exists()
        previous=HERE.parent/'onboard_visual_patrol_pilot/lock.json'
        deps=json.loads(previous.read_text())['files']
        for p in [previous,*[HERE/s for s in ('temporal_lock.py','PROTOCOL.md','mission.py','collect.py','analyze.py')]]:
            deps[str(p.relative_to(BASE))]=sha(p)
        LOCK.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=deps),indent=2)+'\n')
    verify()
    print(sha(LOCK))
