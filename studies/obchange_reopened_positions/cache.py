"""Avoid retrospective source lookups by retaining exact historical positions during indexing."""
from collections import Counter
import gzip,json,math
from pathlib import Path
from extract import HERE,group_names,representative
from replay import label
def run():
    source=json.loads((HERE/"observations.json").read_bytes());jobs=json.loads(gzip.decompress((HERE/"decisions.json.gz").read_bytes()))
    retained={};shared_flags={}
    for x in jobs:
        k=(x["room"],x["prior"],x["name"])
        hist=source["visits"][f'{k[0]}/{k[1]}']; values=group_names(hist)[k[2]];row,ambiguous=representative(values)
        if row:retained[k]=tuple(row["xy"]);shared_flags[k]=ambiguous
    c=Counter()
    for j in jobs:
        k=(j["room"],j["prior"],j["name"]);c["assigned"]+=1
        if k not in retained:continue
        visits=source["visits"][f'{k[0]}/{j["current"]}'];run=j["runs"]["geometry"]
        current=None
        for i in run["current_planes"]:
            m,e=representative([r for r in visits["planes"][str(i)]["receipts"] if r["name"]==j["name"]])
            if m is not None and not e:current=m["xy"];break
        y=label(math.dist(current,retained[k]),.05) if current and not shared_flags[k] else "unknown"
        c["same_as_full"]+=int(y==run["shift"]["0.05"]["grid"]["full"]["answer"]);c["eligible"]+=1
    assert c["same_as_full"]==c["eligible"]
    return {"historical_file_reopens":0,"retained_xy_float64_pairs":len(retained),"added_numeric_payload_bytes":len(retained)*16,"statuses":dict(c),
            "scope":"Historical ingest already paid. Float64 payload excludes container and the shared name, provenance and validity metadata; it is not a storage benchmark."}
if __name__=="__main__":(HERE/"retained_control.json").write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
