"""Check actual dispatch decisions across an entire balanced block of 64 distinct worlds."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
from compare import save
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location("online_tower_live",Path(__file__).with_name("live.py"))
import sys
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
run=module.run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);args=p.parse_args()
    jobs=product(range(64),(1,2),(1024,),(True,))
    with ProcessPoolExecutor(args.workers) as pool:rows=list(pool.map(run,jobs))
    save('live_fullblock.json',dict(missions=len(rows),served=sum(r['service'] for r in rows),root_plans=len(rows),
        destination_plans=sum(z['solver'] for r in rows for z in r['log']),dispatch_callbacks=sum(len(r['log']) for r in rows),
        physical_returns=sum(r['branch']=='return' for r in rows),telemetry_samples=sum(r['samples'] for r in rows),rows=rows))
