"""Measure repeated physical starts and shared evidence in the official assignment catalog."""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "avd_recurrent_history"))
from official_jobs import geometry


def count_distinct(rows, keys):
    return len({tuple(r[k] for k in keys) for r in rows})


def audit(data, traces, out):
    raw = json.loads(gzip.decompress(traces.read_bytes()))
    rooms = {r["ticket"][4] for r in raw["never"]}
    annotations = {s: json.loads((data / s / "annotations_new.json").read_bytes()) for s in rooms}
    def evaluate(record):
        events, t = record["events"], record["ticket"]
        if events[-1][2] != 0:
            assert len(events) == 125
            return "open"
        return "correct" if geometry(annotations[t[4]][events[-1][0]], t[2]) else "wrong"

    reports = {}
    starts = Counter((r["ticket"][4], r["ticket"][2], r["ticket"][3]) for r in raw["never"])
    for mode, rows in raw.items():
        outcomes, seen = [], {}
        for record, baseline in zip(rows, raw["never"]):
            ticket = record["ticket"]
            assert ticket == baseline["ticket"]
            suite, idx, obj, start, room = ticket
            key = (room, obj, start)
            first = record["first"] or {}
            item = dict(room=room, obj=obj, start=start, suite=suite, index=idx, end=record["events"][-1][0],
                        first=first.get("frame"), before=evaluate(baseline), after=evaluate(record),
                        deferred=bool(first.get("chosen_deferral")), steps=len(record["events"]))
            if key in seen:
                assert record["events"] == seen[key]["events"]
                continue
            seen[key] = record
            outcomes.append(item)

        counts = Counter(r["after"] for r in outcomes)
        counts["steps"] = sum(r["steps"] for r in outcomes)
        counts["deferrals"] = sum(r["deferred"] for r in outcomes)
        trans = Counter(r["before"] + "_to_" + r["after"] for r in outcomes)
        gains = [r for r in outcomes if r["before"] != "correct" and r["after"] == "correct"]
        losses = [r for r in outcomes if r["before"] == "correct" and r["after"] != "correct"]
        def sources(subset):
            return dict(unique_starts=len(subset),
                        unique_rooms=count_distinct(subset, ["room"]),
                        unique_room_objects=count_distinct(subset, ["room", "obj"]),
                        unique_first_proposal_views=count_distinct(subset, ["room", "obj", "first"]),
                        unique_final_views=count_distinct(subset, ["room", "obj", "end"]),
                        unique_proposal_and_end_pairs=count_distinct(subset, ["room", "obj", "first", "end"]))
        reports[mode] = dict(counts=counts, transitions=trans, gains=sources(gains), losses=sources(losses))
    summary = dict(trace_sha256=hashlib.sha256(traces.read_bytes()).hexdigest(),
                   official_rows=sum(starts.values()), unique_physical_starts=len(starts),
                   multiplicities=Counter(starts.values()), methods=reports)
    out.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "traces", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    audit(a.data, a.traces, a.out)
