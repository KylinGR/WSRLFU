from hashlib import sha256
import argparse
import json
from pathlib import Path
from writer import HERE, fit, rows
p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
a = p.parse_args()
training = HERE / "training_statistics.jsonl"
x = rows(training)
assert len(x) == 700
model = {"training_sha256": sha256(training.read_bytes()).hexdigest(),
         "multi": fit(x, True), "local": fit(x, False)}
with a.output.open("x") as f:
    json.dump(model, f, indent=2, sort_keys=True)
    f.write("\n")
