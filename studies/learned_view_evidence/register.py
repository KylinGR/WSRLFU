"""Construct the fixed three-way visit partition using author metadata alone."""
import argparse,csv,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/'mobile_view_risk'
SALT='Learned two-sided RGB evidence, registered 30 November 2026 / v1'
def digest(data):return hashlib.sha256(data).hexdigest()
def build(metadata):
    data=metadata.read_bytes();old=json.loads((ORIG/'registry.json').read_text())
    assert digest(data)==old['metadata_sha256']
    oldids={r['visit_id'] for part in ('development','calibration','test') for r in old[part]}
    rows=list(csv.DictReader(data.decode().splitlines()))
    valid=[r for r in rows if r['visit_id'].isdigit() and r['video_id'].isdigit()]
    external={r['visit_id'] for r in valid if r['fold']!='Training'}
    by=defaultdict(list)
    for r in valid:
        if r['fold']=='Training' and r['visit_id'] not in oldids|external:by[r['visit_id']].append(r)
    order=sorted(by,key=lambda k:digest((SALT+'|'+k).encode()))
    assert len(order)==1466 and len(oldids)==194
    candidates=[min(by[k],key=lambda r:int(r['video_id'])) for k in order]
    out={'metadata_sha256':digest(data),'salt':SALT,'excluded_older_registered_visits':len(oldids),'source_named_visit_count':len(by),
         'missing_visit_id_video_rows':sum(not r['visit_id'].isdigit() for r in rows),
         'training':candidates[:700],'calibration':candidates[700:1083],'test':candidates[1083:]}
    name=HERE/'registry.json';serialized=json.dumps(out,indent=2)+'\n'
    if name.exists() and name.read_text()!=serialized:raise RuntimeError('Refusing to replace a different registry')
    name.write_text(serialized)
    (HERE/'registry.sha256').write_text(digest(name.read_bytes())+'  registry.json\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('metadata',type=Path);build(p.parse_args().metadata)
