"""Write once, check indefinitely. Primary source and observer dependencies are part of the lock."""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
FILES=('registry.json','registry.sha256','register.py','acquire.py','views.py','PROTOCOL.md','model.py','observer.joblib','evaluate.py','lock_experiment.py',
       '../mobile_view_risk/reference.py','../mobile_view_risk/source.py','../mobile_view_risk/vision.py')
def sums():return {n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in FILES}
def verify():
    if sums()!=json.loads((HERE/'lock.json').read_text())['sha256']:raise RuntimeError('Seal mismatch')
def freeze():
    out=HERE/'lock.json'
    if out.exists():verify();return
    data={'utc':datetime.now(timezone.utc).isoformat(),'sha256':sums()};out.write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('freeze','verify'));a=p.parse_args();(freeze if a.command=='freeze' else verify)()
