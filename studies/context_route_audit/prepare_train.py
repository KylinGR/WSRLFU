"""Export only research-derived, split-local sufficient statistics from the original study."""
from pathlib import Path
import argparse
import json
from writer import CHANNELS
p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
with args.source.open() as src, args.output.open("x") as out:
    for i, line in enumerate(src):
        r = json.loads(line)
        v = {"visit_id": f"training-{i:03d}", "missing": r["missing"], "gold": r["gold"],
             "iou": [[int(x >= .5) for x in a] for a in r["iou"]],
             "channels": {k: r["channels"][k] for k in CHANNELS}}
        out.write(json.dumps(v, separators=(",", ":")) + "\n")
