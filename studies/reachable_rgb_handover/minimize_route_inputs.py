"""Export sufficient statistics into a fresh offline audit folder, with no source IDs or rectangles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
CHANNELS=('context','target','raw','blind')

def export(target):
    target.mkdir(parents=True,exist_ok=False)
    study=target/'studies'/'reachable_rgb_handover'
    code=target/'studies'/'route_witness_audit'
    study.mkdir(parents=True);code.mkdir(parents=True)
    for n in ('audit_routes.py','evaluate_routes.py','calibration_packet.json','calibration.sha256','results.json','PROTOCOL.md'):
        shutil.copyfile(HERE/n,study/n)
    shutil.copyfile(HERE.parent/'route_witness_audit'/'compiler.py',code/'compiler.py')
    for part in ('calibration','test'):
        name=part+'_values.jsonl'
        with (HERE/name).open() as inp,(study/name).open('x') as out:
            for i,line in enumerate(inp):
                r=json.loads(line)
                public={'visit_id':f'{part}-{i:03d}','gold':r['gold'],'missing':r['missing'],
                    'iou':[[int(v>=.5) for v in f] for f in r['iou']],
                    'channels':{c:{k:r['channels'][c][k] for k in ('sign','grade')} for c in CHANNELS}}
                out.write(json.dumps(public,separators=(',',':'))+'\n')
    files=[p for p in sorted(target.rglob('*')) if p.is_file()]
    (target/'SHA256SUMS').write_text(''.join(sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(target))+'\n' for p in files))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    export(p.parse_args().output)
