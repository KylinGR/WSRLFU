"""Check timestamp-atomic field reports and the information available at a purchased packet boundary."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from replay import HERE, SIBLING, UNKNOWN, load_return


def audit(args):
    raw, directory, session = args
    archive = load_return(raw, session["log"], session["parts"])
    record = json.loads((directory/(session["log"]+".json")).read_text())
    result=Counter()
    for row in record["records"]:
        job=row["job"]
        need=tuple(row["answer"]) if row["answer"] is not None else None
        fields=[UNKNOWN]*4
        after=[UNKNOWN]*4
        emitted=None
        emit_stamp=None
        for w in row["bought"]:
            values=archive["responses"][w,job]
            stamps=archive["stamps"][w,job]
            for t in sorted(set(stamps[stamps>=0])):
                for f in range(4):
                    if stamps[f]==t and after[f]==UNKNOWN:
                        after[f]=int(values[f])
                if emitted is not None:
                    continue
                fields=after.copy()
                if row["contract"]=="status" and 1 in fields:
                    emitted=(1,)
                elif UNKNOWN not in fields:
                    emitted=tuple(fields) if row["contract"]=="raw" else (0,)
                if emitted is not None:
                    emit_stamp=int(t)
        assert emitted==need
        if emitted is not None:
            assert (emit_stamp-int(archive["times"][0]))/1e6==row["seconds"]
        result["episodes_checked"]+=1
        if row["policy"]=="scope" and row["contract"]=="status" and emitted is not None:
            result["scope_status_reports"]+=1
            result["original_partial_at_emit"]+= UNKNOWN in row["receipts"]
            result["atomic_partial_at_emit"]+= UNKNOWN in fields
            result["partial_at_end_of_reserved_packet"]+=UNKNOWN in after
            result["ordering_changed_snapshot"]+=fields!=row["receipts"]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path, required=True)
    parser.add_argument("--results",type=Path, required=True)
    args=parser.parse_args()
    ids=json.loads((HERE/"freeze.json").read_text())["policy_holdout_ids"]
    sessions=[r for r in json.loads((SIBLING/"registry.json").read_text()) if r["log"] in ids]
    with ProcessPoolExecutor(max_workers=4) as pool:
        tables=list(pool.map(audit,[(args.raw,args.results,s) for s in sessions]))
    total=sum(tables, Counter())
    (args.results/"atomic_audit.json").write_text(json.dumps(dict(total),indent=2)+"\n")
    print(dict(total))
