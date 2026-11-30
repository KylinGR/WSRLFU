"""Independent join of enrolled visit/split identities and the three selected source timestamps."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

def compare(records,registry,sources):
    rows=[json.loads(l) for l in records.read_text().splitlines() if l.strip()]
    reg=json.loads(registry.read_text());keys={};n_by={}
    for stage,target in [('development','development'),('calibration','calibration'),('test','evaluation')]:
        n_by[target]=len(reg[stage])
        for rec in reg[stage]:
            key=str(rec['visit_id'])
            assert key not in keys
            keys[key]=(target,str(rec['video_id']))
    assert n_by=={'development':12,'calibration':91,'evaluation':91}
    assert len(rows)==len(keys) and set(keys)=={str(r['visit_id']) for r in rows}
    digest={}
    for row in rows:
        visit=str(row['visit_id'])
        stage,video=keys[visit]
        assert stage==row['split']
        path=sources/video/'source.json'
        src=json.loads(path.read_text())
        assert str(src['visit']['video_id'])==video and str(src['visit']['visit_id'])==visit
        ts=src['times']
        assert len(ts)==3 and ts==sorted(set(ts))
        assert [f['frame_id'] for f in row['frames']]==[f'{video}_{t:.3f}' for t in ts]
        digest[visit]={'video_id':video,'split':stage,'source_times':ts,'source_manifest_sha256':sha256(path.read_bytes()).hexdigest()}
    return {'split_counts':n_by,'matched_frame_ids':3*len(rows),'matched_formal_frame_ids':3*(91+91),
            'sources':digest,'input_sha256':sha256(records.read_bytes()).hexdigest(),'registry_sha256':sha256(registry.read_bytes()).hexdigest()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('records',type=Path);p.add_argument('registry',type=Path)
    p.add_argument('source_root',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    r=compare(a.records,a.registry,a.source_root)
    a.destination.write_text(json.dumps(r,indent=2)+'\n')
    print(r['split_counts'],r['matched_frame_ids'],r['matched_formal_frame_ids'])
