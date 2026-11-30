"""Repeat 32 pre-indexed closed-loop integrations across all appearances and compare the complete observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import run
H=Path(__file__).resolve().parent
def worker(job):
    mode,i=job
    sim=run.Scene(mode);out=[]
    with TemporaryDirectory() as tmp:
        for t in (0,1):
            w=i;d=Path(tmp)/str(t);run.evaluate_mission(sim,i,w,t,d,True);old=H/'test_raw'/mode/f'{i:03d}'/f'w{w}'/f't{t}'
            x=json.loads((d/'mission.json').read_bytes());r=json.loads((old/'mission.json').read_bytes())
            out.append(dict(mode=mode,layout=i,world=w,target=t,route_and_report_identical=(x['returned'],x['declared'],x['final_memory'])==(r['returned'],r['declared'],r['final_memory']),
                track_exact=np.array_equal(np.load(d/'trace.npz')['trajectory'],np.load(old/'trace.npz')['trajectory']),
                raw_rgb_hashes=sum(a['sha']==b['sha'] for a,b in zip(x['reads'],r['reads']) if a['turned']),purchased=sum(b['turned'] for b in r['reads']),
                camera_feature_match=sum(a['feat']==b['feat'] for a,b in zip(x['reads'],r['reads']) if a['turned']),mesh_votes_match=sum(a['source_votes']==b['source_votes'] for a,b in zip(x['reads'],r['reads']) if a['turned'])))
    sim.render.close();return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        rows=[r for group in ex.map(worker,[(m,i) for m in run.MODES for i in range(4)]) for r in group]
    counts={k:sum(v[k] for v in rows) for k in ('route_and_report_identical','track_exact','raw_rgb_hashes','purchased','camera_feature_match','mesh_votes_match')}
    (H/'replay.json').write_text(json.dumps(dict(cases=rows,counts=counts),sort_keys=True,indent=2)+'\n');print(counts)
