"""Recompute the archival ANYmal decision audit from the included survey-derived labels, without a network."""
import hashlib,json,os,subprocess,sys,tempfile,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    study=ROOT/'studies/grandtour_model_audits'
    upstream=ROOT/'studies/field_receipt_opportunity/jobs.json'
    source=json.loads((study/'offline_inputs/source_hashes.json').read_bytes())
    assert hashlib.sha256(upstream.read_bytes()).hexdigest()==source['legacy_jobs_sha256']
    with tempfile.TemporaryDirectory(prefix='grandtour-archival-') as name:
        work=Path(name)/'studies';target=work/'grandtour_model_audits'
        shutil.copytree(study,target,ignore=shutil.ignore_patterns('__pycache__'))
        (work/'field_receipt_opportunity').mkdir();shutil.copy2(upstream,work/'field_receipt_opportunity/jobs.json')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for cmd in [('offline.py',),('independent_audit.py',),('sensitivity.py','verify'),('verify_primary.py',),('chronology_run.py','verify')]:
            subprocess.run([sys.executable,*cmd],cwd=target,env=env,check=True)
        assert (study/'independent_audit.json').read_bytes()==(target/'independent_audit.json').read_bytes()
    print('PASS, all five-source field decisions four archive-location refits and strictly previous-day comparisons verified.')
if __name__=='__main__':main()
