"""Audit the timing design and descriptive medians independently of the timed program."""
from pathlib import Path
from statistics import median
import json
import sys
import numpy as np

def verify(raw,summary):
    table=raw['records']; modes={'atomic','partial'};reps={v['rep'] for v in table}
    windows={(v['room'],v['old']) for v in table}
    assert len(reps)==6 and len(windows)==11 and len(table)==132
    for cell in windows:
        for mode in modes:
            obs=[x for x in table if (x['room'],x['old'])==cell and x['mode']==mode]
            assert sorted(x['rep'] for x in obs)==sorted(reps)
            assert sorted(x['order'] for x in obs)==[0,0,0,1,1,1]
            assert all(x['wall_s']>0 and x['cpu_s']>0 for x in obs)
            for k in ('grants','native_reads','all_pcd_bytes','all_table_bytes'):
                assert len({x[k] for x in obs})==1
    for kind,published in summary['timing'].items():
        difference=[]
        for cell in sorted(windows):
            get=lambda mode:median(x[kind] for x in table if (x['room'],x['old'])==cell and x['mode']==mode)
            joint=get('partial')-get('atomic');difference.append(joint)
            assert abs(published['by_window'][cell[0]+'/'+str(cell[1])]['paired_difference']-joint)<1.e-10
        sample=np.random.default_rng(236022).integers(0,len(windows),size=(10000,len(windows)))
        endpoints=np.quantile(np.sum(np.asarray(difference)[sample],axis=1),[.025,.975])
        np.testing.assert_allclose(endpoints,published['window_paired_interval'],rtol=0,atol=1.e-12)
    return {'observations_checked':len(table),'balanced_windows':len(windows),'complete_paired_repetitions':len(reps),
            'independent_interval_reconstruction':True}

if __name__=='__main__':
    data,summary,out=(Path(s) for s in sys.argv[1:])
    out.write_text(json.dumps(verify(json.loads(data.read_text()),json.loads(summary.read_text())),indent=2,sort_keys=True)+'\n')
