"""Offline standalone reproduction of minimized purchased-RGB analysis results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def main(path,save):
    study=Path('studies/learned_view_evidence')
    expected=('cutoffs.json','calibration.sha256','results.json','traces.jsonl.gz','stream_audit.json')
    hashes={k:hashlib.sha256((path/study/k).read_bytes()).hexdigest() for k in expected}
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);work=d/study;work.mkdir(parents=True)
        locked=json.loads((path/study/'lock.json').read_text())['sha256']
        for name in (*locked,'lock.json','stream_audit.py','calibration_values.jsonl','test_values.jsonl'):
            dest=work/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path/study/name,dest)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for command in (['lock_experiment.py','verify'],['evaluate.py','calibrate'],['evaluate.py','run']):
            subprocess.run([sys.executable,*command],cwd=work,env=env,check=True)
        with (work/'stream_audit.json').open('wb') as s:
            subprocess.run([sys.executable,'stream_audit.py'],cwd=work,env=env,check=True,stdout=s)
        actual={k:hashlib.sha256((work/k).read_bytes()).hexdigest() for k in expected}
        if actual!=hashes:raise RuntimeError('Mismatch: '+str([k for k in expected if hashes[k]!=actual[k]]))
        a=json.loads((work/'results.json').read_text())['methods']['context']['0.05']['provenance']
        aud=json.loads((work/'stream_audit.json').read_text())
        totals=a['schedules']['priority']['total']
        out=dict(verified_files=list(expected),test_visits=383,task_family_failure_visits=a['family_fail_truth_provenance_atomic'][1],
                 questions=totals['questions'],supported=totals['supported'],supported_after_two_or_more=totals['supported_after_two_plus'],
                 wrong=totals['wrong'],indeterminate=totals['indeterminate_truth'],abstain=totals['abstain'],
                 independent_cutoffs=aud['cutoffs_verified'],independent_family_counts=aud['test_family_counts_verified'],
                 independent_paid_trajectories=aud['live_trace_decisions_verified'])
        text=json.dumps(out,indent=2,sort_keys=True)+'\n'
        if save:save.write_text(text)
        print(text,end='')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--json',type=Path);a=p.parse_args()
    main(Path(__file__).resolve().parent,a.json)
