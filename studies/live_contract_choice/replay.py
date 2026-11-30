"""Core numerical reproduction from released branch statistics and live output records."""
from pathlib import Path
import gzip,json,hashlib
from planner import train
from analyze import evaluate
from independent import audit
HERE=Path(__file__).resolve().parent
def run():
    inp=HERE/"public_inputs.json.gz"
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==(HERE/"public_inputs.sha256").read_text().split()[0]
    with gzip.open(inp,"rt") as f:data=json.load(f)
    p=train(data["fit"]);assert p==json.loads((HERE/"plans.json").read_bytes())
    d=evaluate(data["test"],p,data["live"]);assert d==json.loads((HERE/"results.json").read_bytes())
    audit(data["fit"],data["test"],d)
    return {k:d[k] for k in ('primary_shared_minus_free','world_paired_switches','hypothetical_copy_of_forecast_without_new_source','both_contracts')}
if __name__=="__main__":print(json.dumps(run(),indent=2,sort_keys=True))
