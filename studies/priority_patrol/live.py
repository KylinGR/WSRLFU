"""Withhold the dispatch callback until the moving robot reaches the final station."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
from collect import check, design
from contracts import ORDERS, needs_origin

HERE=Path(__file__).resolve().parent

def run_layout(i):
    from scene import Tower
    c=design('test',i)
    source=HERE/'test_raw'/f'layout_{i:03d}.json'
    original=json.loads(source.read_bytes())
    sim=Tower(c['height'])
    result=[]
    with np.load(source.with_suffix('.npz')) as stored:
        for direction in ('up','down'):
            for job in ('none','lowest','highest'):
                observed=[]
                def at_dispatch(receipts):
                    observed.append(tuple((v['floor'],tuple(v['bits']),v['time']) for v in receipts))
                    return job!='none' and needs_origin(receipts,ORDERS[job])
                row,trace=sim.patrol(c,direction,'pass',at_dispatch)
                branch=row['branch']
                key=direction+'_'+branch
                assert row==original['rows'][key],(i,direction,job)
                np.testing.assert_array_equal(trace,stored[key])
                result.append(dict(layout=i,route=direction,order=job,branch=branch,callbacks=len(observed),
                    returned=branch=='return',frames=len(trace),service=row['service']))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    check()
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[row for block in pool.map(run_layout,range(16)) for row in block]
    out=dict(missions=len(rows),completed=sum(r['service'] for r in rows),matched_missions=len(rows),
        dispatch_calls=sum(r['callbacks'] for r in rows),returns=sum(r['returned'] for r in rows),
        verified_samples=sum(r['frames'] for r in rows),by_mission=rows)
    (HERE/'live.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='by_mission'})
