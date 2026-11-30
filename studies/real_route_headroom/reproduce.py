"""Rebuild the released sufficient-statistic analysis and verify independent mathematical checks."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json,os,shutil,subprocess,sys
HERE=Path(__file__).resolve().parent
SCRIPTS=('diagnose.py','prices.py','verify.py','proposal_summary.py','reliability.py')
RESULTS=('diagnosis.json','price_results.json','offline_audit.json','proposal_results.json','conditional_reliability.json')
def checksum(p):return sha256(p.read_bytes()).hexdigest()
def run():
    for line in (HERE/'source.sha256').read_text().splitlines():
        h,name=line.split('  ',1);p=HERE/name
        if checksum(p)!=h:raise ValueError('Digest mismatch: '+name)
    with TemporaryDirectory() as tmp:
        base=Path(tmp)/'studies';work=base/HERE.name;work.mkdir(parents=True)
        for n in SCRIPTS:shutil.copyfile(HERE/n,work/n)
        shutil.copytree(HERE/'inputs',work/'inputs')
        shutil.copyfile(HERE/'proposal_bits.json',work/'proposal_bits.json')
        old=base/'active_vision_patrol';old.mkdir();shutil.copyfile(HERE.parent/'active_vision_patrol/planner.py',old/'planner.py')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for script in SCRIPTS:subprocess.run([sys.executable,script],cwd=work,env=env,stdout=subprocess.PIPE,check=True)
        for n in RESULTS:
            if checksum(HERE/n)!=checksum(work/n):raise ValueError('Non-reproducible output: '+n)
        d=json.loads((work/'diagnosis.json').read_bytes())
        return {'status':'passed','exact_output_hashes':{n:checksum(work/n) for n in RESULTS},'partition':d['all_policies']['contingent']['partition'],'source_and_detector_ceiling':[d['fitted_controller_rates']['reference_solvable']['n'],d['fitted_controller_rates']['detector_given_reference']['n']],'both_supported_on_changed_endpoints':d['matched_endpoint_pairs']['both_actually_issued_supported']}
if __name__=='__main__':print(json.dumps(run(),indent=2))
