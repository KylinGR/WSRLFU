"""Register new held-out geometry seeds after an independently diagnosed source coordinate error."""
from pathlib import Path
from hashlib import sha256
import json
from registry import TRAIN, TEST as INITIAL, DEV
ROOT=Path(__file__).resolve().parent
TEST={scene:[start+2_000_000,n] for scene,(start,n) in INITIAL.items()}
def write():
    cfg=json.loads((ROOT/'freeze.json').read_bytes())
    assert all(sha256((ROOT/n).read_bytes()).hexdigest()==value for n,value in cfg['sha256'].items())
    assert not (ROOT/'corrected_fit.json').exists() and not (ROOT/'corrected_test').exists() and not (ROOT/'physical_lock.json').exists()
    old=sorted((ROOT/'test').glob('*/*.json'))
    inputs=['freeze.json','fit_lock.json','COORDINATES.md','canonicalize.py','development_rays.py','audit_replica_coordinates.py','hm3d_development_alignment.py','axis_development_corrected.json','axis_development_visual_only.json','hm3d_axis_development.json','physical_amendment.py','evaluate.py','audit.py']
    sig=dict(temporary_trial_records_preserved_without_inspecting_scientific_results=len(old),original_test_files_sha256={str(x.relative_to(ROOT)):sha256(x.read_bytes()).hexdigest() for x in old},development=DEV,training=TRAIN,test=TEST,sha256={x:sha256((ROOT/x).read_bytes()).hexdigest() for x in inputs})
    (ROOT/'physical_lock.json').write_text(json.dumps(sig,indent=2)+'\n')
if __name__=='__main__':write()
