"""Fit in isolated working directories; each process sees exactly one arm's projected row table."""
from pathlib import Path
from collections import Counter
import json,os,shutil,subprocess,sys,tempfile
from design import H,save,verify,seal,sha
def main():
    verify('design_lock.json');assert not (H/'raw/test').exists() and not (H/'evaluation_lock.json').exists()
    policy={};meta={}
    for arm in ('logged','full'):
        source=H/(arm+'_observations.json')
        with tempfile.TemporaryDirectory(prefix='receipt-arm-') as work:
            w=Path(work)
            for f in ('learning.py','fit_arm.py'):shutil.copyfile(H/f,w/f)
            shutil.copyfile(source,w/'observations.json')
            env={'PATH':'/usr/bin:/bin','HOME':str(w),'LANG':'C.UTF-8','PYTHONPATH':os.environ.get('PYTHONPATH',''),'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
            subprocess.run(['unshare','-n','--',sys.executable,w/'fit_arm.py',arm],cwd=w,env=env,check=True)
            fit=json.loads((w/'models.json').read_bytes());policy.update(fit)
            rows=json.loads(source.read_bytes());meta[arm]=dict(patrols=len(rows),input_sha256=sha(source),source_fields=sorted(rows[0]),paid_images=sum(r['views'] for r in rows),
                actual_item_exposures=sum(r['item_views'] for r in rows),total_native_seconds=sum(r['whole_seconds'] for r in rows),outcome_read=sorted(Counter(r['obs'] for r in rows).items()),
                source_witness=sorted(Counter(r['witness'] for r in rows).items()),paths=dict(Counter(z['path'] for z in rows)),nuisance_layouts=576 if arm=='logged' else 96)
    xp=H.parent/'rgb_alias_option/plans.json';external=json.loads(xp.read_bytes())['optional_sighted'];policy['published_full']={'external':external['terminal'],'front':{}}
    for f,a in external['roots'].items():
        nxt={k.split('/')[1]:p.removeprefix('s_') for k,p in external['routes'].items() if k.split('/')[0]==f}
        policy['published_full']['front'][f]={'first':a,'next':nxt}
    save(H/'policy.json',dict(policies=policy,exposure=meta))
    fs=[H/q for q in ('design_lock.json','project.py','learning.py','fit_arm.py','fit.py','assess.py','logged_observations.json','full_observations.json','policy.json')];fs.append(xp)
    seal('evaluation_lock.json',fs,dict(arms_fitted_separately=True,training_world_reset_logged=0,new_test_layouts_generated_before_seal=0))
if __name__=='__main__':main()
