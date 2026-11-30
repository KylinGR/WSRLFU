from pathlib import Path
import gzip, json,hashlib
from decision import rules,MODES,evaluate
HERE=Path(__file__).resolve().parent
def run():
    manifest=json.loads((HERE/"public_expected.json").read_bytes())
    raw=HERE/"branch_statistics.json.gz"
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==manifest["input_sha256"]
    with gzip.open(raw,"rt") as f: data=json.load(f)
    trained={m:rules(data["fit"],m) for m in MODES}
    plans=json.loads((HERE/"plans.json").read_bytes());assert trained==plans
    results=evaluate(data["test"],trained,60)
    assert results==json.loads((HERE/"results.json").read_bytes())
    return dict(loss=results["mean_priced"],elapsed=results["mean_seconds"],counts=results["counts"],contrasts=results["contrasts"])
if __name__=="__main__":print(json.dumps(run(),indent=2,sort_keys=True))
