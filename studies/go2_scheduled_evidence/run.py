"""Native prospective deadline and archive experiment on a simulated two-floor Unitree Go2."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "priced_archive_patrol"))
from native_run import PricedPatrol, original

SEEDS = {"fit":1863501201, "test":1863601201}
SIZES = {"fit":6, "test":12}
LEADS = (24,31,38,45)
LAGS = (4,8,12)


def start():
    global sim
    original.BASE.update(SEEDS)
    sim = PricedPatrol()


def branch(job):
    dest, split, i, wing, lead, lag = job
    folder = dest / split / f"{i:02d}_{wing}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"lead{lead}_lag{lag}.json"
    if path.exists():
        return
    c = original.spec(split, i, wing, 0, "fixed_optics")
    c["lead"] = float(lead)
    def choose(stage, signal, memo, before, after):
        if stage == "front":
            if lag == 0 and not before:
                return "read0"
            return "side"
        if signal != 1:
            return "pass"
        if lag and not after:
            return "read0"
        return "descend"
    with tempfile.TemporaryDirectory() as tmp:
        run = sim.execute(c, choose, lambda side: 1, (0,lag), Path(tmp))
    run.update(split=split,layout=i, wing=wing, lead=lead, lag=lag, seed=c["seed"])
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(run, sort_keys=True, separators=(",",":")) + "\n")
    temp.replace(path)


def acquire(dest, split, workers, frozen):
    if split == "test":
        assert frozen and frozen.exists()
        plan = json.loads(frozen.read_bytes())
        assert len(plan["early"]) == 12
    jobs = [(dest,split,i,g,t,d) for i,g,t,d in itertools.product(range(SIZES[split]), (0,1), LEADS, (0,*LAGS))]
    with ProcessPoolExecutor(workers, initializer=start) as pool:
        for n, _ in enumerate(pool.map(branch, jobs), 1):
            if n % 32 == 0:
                print(n, "/", len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SIZES)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    acquire(a.out, a.split, a.workers, a.frozen)
