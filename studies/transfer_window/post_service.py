"""Check that a scheduled dispatch really happens after an early pass, without changing the stopping time charged to the agent."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,tempfile,time
import numpy as np
from apparatus import HERE,Window,layout,END
from trial_lock import verify
def boot():
    global sim
    verify('test');sim=Window()
def one(job):
    i,l,b=job
    receipt=HERE/'test_raw'/f'{i:03}'/f's{l}c{b}/pass/episode.json'
    start=time.monotonic()
    while not receipt.exists():
        if time.monotonic()-start>900:raise TimeoutError(str(receipt))
        time.sleep(1)
    with tempfile.TemporaryDirectory() as t:
        r,tr=sim.run(layout('test',i,b,l),lambda f,s:'pass',Path(t))
        end0=r['elapsed'];deadline=sim.release_time+15.;xs=[[sim.d.time,float(sim.d.qpos[sim.rail])]]
        while sim.d.time<deadline and not sim.fail:
            clock=sim.d.time;sim.step(sim.locomotion(END['up']))
            xs.append([sim.d.time,float(sim.d.qpos[sim.rail])])
            if sim.d.time<=clock:break
        a=np.asarray(xs);on=a[(a[:,0]>=sim.release_time)&(a[:,0]<sim.release_time+6.5)]
        return dict(i=i,lead=r['assignment']['lead'],cargo=b,service=r['completed'],elapsed=end0,release=sim.release_time,
            same_as_original=r['elapsed']==json.loads(receipt.read_text())['elapsed'],
            completed_monitor=bool(sim.d.time>=deadline),after_service_crossing=bool(len(on) and np.any(np.abs(on[:,1])<.10)),
            final_rail=float(sim.d.qpos[sim.rail]),monitored_seconds=float(sim.d.time-end0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    with ProcessPoolExecutor(args.workers,initializer=boot) as ex:rows=list(ex.map(one,[(i,l,b) for i in range(80) for l in (0,1) for b in (0,1)]))
    (HERE/'post_service.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
