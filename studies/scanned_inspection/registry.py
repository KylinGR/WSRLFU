"""Prospective source assignments, independent of any semantic image or hidden object label."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
DEV={'apartment_0':[16801001,2]}
TRAIN={'hm3d:CFVBbU9Rsyb':[16810001,24],'hm3d:NBg5UqG3di3':[16811001,24],'apartment_0':[16812001,24],'apartment_1':[16813001,24]}
TEST={scene:[16830001+1000*i,16] for i,scene in enumerate(('apartment_2','frl_apartment_0','hotel_0','office_0','office_1','office_2','office_3','office_4','room_0','room_1','room_2','hm3d:GLAQ4DNUx5U'))}
def family(scene):return scene.split(':')[0] if ':' in scene else scene.rsplit('_',1)[0]
def manifest():
    files=['analysis_plan.md','PROTOCOL.md','camera.py','observer.py','receipts.py','inspect_scene.py','planner.py','service.py','registry.py']
    return {'development':DEV,'training':TRAIN,'test':TEST,'test_families':{s:family(s) for s in TEST},
            'sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}}
if __name__=='__main__':
    path=ROOT/'freeze.json'
    if path.exists():raise SystemExit('registry already frozen')
    if any((ROOT/x).exists() for x in ('training','test','fit.json')):raise SystemExit('registered crop already present')
    path.write_text(json.dumps(manifest(),indent=2)+'\n')
