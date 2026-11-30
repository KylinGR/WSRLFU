"""Check the archived outputs and optionally repeat the time-limited benchmark."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import pysat

HERE=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],cwd=HERE,check=True)
def load(path):return json.loads(path.read_text())
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--timed-output",type=Path,help="Fresh folder for new one-second capped searches. Timing and censoring may vary.")
    a.add_argument("--workers",type=int,default=5)
    opts=a.parse_args()
    if pysat.__version__!="1.9.dev25":raise RuntimeError("Use python-sat==1.9.dev25 for this reproduction")
    for line in (HERE/"freeze.sha256").read_text().splitlines():
        h,p=line.split("  ",1)
        assert sha256((HERE/p).read_bytes()).hexdigest()==h,p
    with TemporaryDirectory(prefix="verify-minimum-source-") as tmp:
        root=Path(tmp)
        run("summarize.py",HERE/"instances.json",HERE/"raw.jsonl",root/"summary.json")
        archived,actual=load(HERE/"results.json"),load(root/"summary.json")
        for x in (archived,actual):x.pop("observed_preflight_median_ms")
        assert archived==actual
        run("property_check.py",root/"property.json")
        assert load(root/"property.json")==load(HERE/"property.json")
    if opts.timed_output:
        root=opts.timed_output.resolve();root.mkdir(parents=True,exist_ok=False)
        run("benchmark.py",HERE/"instances.json",root/"raw.jsonl","--workers",opts.workers)
        run("summarize.py",HERE/"instances.json",root/"raw.jsonl",root/"results.json")
    print("All 2,580 archived solver outputs and all 2,048 additional input-contract truth checks verified.")
if __name__=="__main__":main()
