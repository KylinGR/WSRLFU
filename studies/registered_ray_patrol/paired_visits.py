"""Descriptive visit-bootstrap contrasts for the locked K=16 policy and source accesses."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from source import write
BASE=Path(__file__).resolve().parent
def main():
    v=json.loads((BASE/'certificate_results.json').read_text())['k16_witness']['cold']['per_visit'];names=sorted(v)
    rows={}
    for name,b in v.items():
        a=b['methods'];n=b['jobs'];base=a['paired'];mid=a['midpoint']
        def values(x):return [x['physical'].get(k,0) for k in ('correct','wrong')]
        pc,pw=values(base);mc,mw=values(mid)
        rows[name]=dict(jobs=n,paired_first_late=base['late'],midpoint_action_disagreement=mid['disagrees_with_full'],paired_minus_midpoint_correct=pc-mc,paired_minus_midpoint_net=(pc-pw)-(mc-mw),full_minus_paired_reads=a['full']['queries']-base['queries'],independent_minus_paired_reads=a['independent']['queries']-base['queries'],identity_aware_minus_paired_reads=a['independent_identity']['queries']-base['queries'])
    keys=[k for k in rows[names[0]] if k not in ('jobs','paired_first_late')];units=12;draw=np.random.default_rng(61219013).integers(0,units,(20000,units));ns=np.array([rows[n]['jobs'] for n in names]);den=ns[draw].sum(axis=1);stats={}
    for k in keys:
        x=np.array([rows[n][k] for n in names]);boot=x[draw].sum(axis=1)[den>0]/den[den>0]
        stats[k]=dict(total=int(x.sum()),mean_per_ticket=float(x.sum()/ns.sum()),visit_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),mean_over_9_nonempty_visit_rates=float(np.mean(x[ns>0]/ns[ns>0])),visits_positive_zero_negative=[int((x>0).sum()),int((x==0).sum()),int((x<0).sum())])
    write(BASE/'paired_visits.json',dict(design='Post-primary descriptive visit resampling, fixed K16',seed=61219013,draws=20000,visits=rows,contrasts=stats))
if __name__=='__main__':main()
