"""A capability-limited route auditor for the recorded three-frame path.

Unproved contextual rankings always use both permitted histories. A local or
anchored score is constructed from its candidate's prescribed capability set.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from writer import HERE, MASKS, NAMES, priority, rows


class FrameAccess:
    def __init__(self, values, allowed):
        self.values = {f: values[f] for f in allowed}

    def __getitem__(self, frame):
        if frame not in self.values:
            raise PermissionError("unbought frame")
        return self.values[frame]


def exposed(row, allowed):
    return {"missing": FrameAccess(row["missing"], allowed),
            "channels": {ch: {k: FrameAccess(v, allowed) for k, v in feat.items()}
                         for ch, feat in row["channels"].items()}}


def rank_on(row, mask, f, c, mode, parameters):
    if mode == "contextual":
        allowed = mask
    elif mode == "anchored":
        allowed = tuple(dict.fromkeys((0, 1, f)))
    elif mode in ("original", "local"):
        allowed = (f,)
    else:
        raise ValueError("unregistered selector")
    if not set(allowed) <= set(mask):
        raise PermissionError("required context has not arrived")
    return priority(exposed(row, allowed), f, c, allowed, mode, parameters)


def check_all(data, params):
    counts = Counter()
    for row in data:
        for mode in NAMES:
            for c in range(3):
                grades = [a[c] for a in row["channels"]["context"]["grade"]]
                signs = [a[c] for a in row["channels"]["context"]["sign"]]
                ranking = {}
                for mask in MASKS:
                    order = sorted(mask,key=lambda f: (-rank_on(row, mask, f, c, mode, params), f))
                    reference = sorted(mask,key=lambda f: (-priority(row, f, c, mask, mode, params), f))
                    assert order == reference
                    ranking[mask] = order
                    counts["validated_mask_orderings"] += 1
                # Each grade is an entire equivalence band for the local eligibility gate.
                for level in sorted({0, *(g+1 for g in grades if 0 <= g < 1000)}):
                    for requested in (0,1):
                        def selected(mask):
                            return next((f for f in ranking[mask] if grades[f] >= level and signs[f] == requested), None)
                        a,b=selected(MASKS[0]),selected(MASKS[1])
                        reference = {k for k in (a,b) if k is not None}
                        if mode == "contextual":
                            # No fixed-ranking certificate exists for this writer.
                            chosen = {selected(m) for m in MASKS} - {None}
                            counts["exact_fallback_bands"] += 1
                        else:
                            chosen = {k for k in (a, b if b == 2 else None) if k is not None}
                            counts["certified_closure_bands"] += 1
                        if chosen != reference:
                            raise ValueError("automatic auditor lost a feasible witness")
    # Negative controls for the observation boundary and separation of reference labels.
    view=exposed(data[0], (0,1))
    try:
        view["channels"]["context"]["sign"][2]
    except PermissionError:
        pass
    else:
        raise ValueError("a missing image was visible to the writer")
    assert not {"gold","iou"} & view.keys()
    return dict(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    params=json.loads((HERE/"fitted.json").read_text())
    report={part:check_all(rows(a.inputs/(part+"_values.jsonl")),params) for part in ("calibration","test")}
    with a.output.open("x") as out:
        json.dump(report,out,indent=2,sort_keys=True)
        out.write("\n")
