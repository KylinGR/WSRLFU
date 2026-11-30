"""Replay every admissible citation at every grade and compare safe and shortcut auditors."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import norm
from checker import exhaustive
from writer import HERE, MASKS, NAMES, licensed, priority, rows


def pick(ids, signs, grades, sign, cutoff, keys):
    allowed = [f for f in ids if signs[f] == sign and grades[f] >= cutoff]
    return max(allowed, key=lambda f: (keys[f], -f)) if allowed else -1


def empirical_wilson(k, n):
    p, z = k/n, float(norm.ppf(.975))
    center, half = (p+z*z/(2*n)), z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [float((center-half)/(1+z*z/n)), float((center+half)/(1+z*z/n))]


def tag(row, f, c, sign):
    if f < 0: return "withheld"
    if licensed(row, f, c, sign): return "supported"
    if row["gold"][f][c] < 0: return "indeterminate"
    if row["gold"][f][c] != sign: return "wrong"
    return "bad_localization"


def analyze(part, records, model, cutoffs):
    blocks = {}
    cases = []
    for name in NAMES:
        n = len(records)
        last = {"exact": np.zeros(n, int), "closure": np.zeros(n, int)}
        level_risk = {"exact": Counter(), "closure": Counter()}
        aggregate = Counter()
        removed = {str(c) + "/" + str(s): Counter() for c in range(3) for s in (0,1)}
        cross_rates = {}
        labels_by_visit = np.zeros((n, 9), dtype=int)
        checkpoint = {0, 950, *cutoffs.get(name, {}).values()}
        for sample, row in enumerate(records):
            any_bad = np.zeros((2, 1001), bool)
            for c in range(3):
                values = row["channels"]["context"]
                signs = [v[c] for v in values["sign"]]
                grades = [v[c] for v in values["grade"]]
                rank = {mask: [priority(row, f, c, mask, name, model) if f in mask else -np.inf
                               for f in range(3)] for mask in MASKS}
                for request in (0,1):
                    cat = removed[f"{c}/{request}"]
                    licensed_flags = np.array([licensed(row, f, c, request) for f in range(3)])
                    walked, minimum, actual = exhaustive(signs, grades, request, rank)
                    starts = sorted({0, 1001, *(g+1 for g in grades if 0 <= g <= 1000)})
                    query_events = set()
                    for lo, hi in zip(starts, starts[1:]):
                        at_anchor = pick(MASKS[0], signs, grades, request, lo, rank[MASKS[0]])
                        at_full = pick(MASKS[1], signs, grades, request, lo, rank[MASKS[1]])
                        full_set = {v for v in (at_anchor, at_full) if v >= 0}
                        closure_set = ({at_anchor} if at_anchor >= 0 else set()) | ({2} if at_full == 2 else set())
                        got = np.array([f in full_set for f in range(3)])
                        expected_cost = np.array([1 if f == at_anchor else 3 if f == at_full else 100 for f in range(3)])
                        if not (np.all(walked[lo:hi] == got) and np.all(minimum[lo:hi] == expected_cost)
                                and np.all(actual[3][lo:hi] == at_anchor) and np.all(actual[7][lo:hi] == at_full)):
                            raise ValueError("All-level independent walk enumeration failed")
                        if name != "contextual" and closure_set != full_set:
                            raise ValueError("Fixed-order control violated contraction")
                        if not closure_set <= full_set:
                            raise ValueError("Shortcut fabricated an unattainable citation")
                        true_bad = any(not licensed_flags[f] for f in full_set)
                        short_bad = any(not licensed_flags[f] for f in closure_set)
                        any_bad[0, lo:hi] |= true_bad
                        any_bad[1, lo:hi] |= short_bad
                        missing = full_set - closure_set
                        events = {"miss": bool(missing),
                                  "miss_unlicensed": any(not licensed_flags[f] for f in missing),
                                  "query_risk_missed": true_bad and not short_bad}
                        for event, happened in events.items():
                            if happened:
                                query_events.add(event)
                                cat["levels_" + event] += hi-lo
                                if lo <= 950 < hi: cat["at950_" + event] += 1
                                if lo == 0: cat["at0_" + event] += 1
                        if (events["miss_unlicensed"] and name == "contextual"
                                and not any(r["sign"] == request for r in cases)):
                            cases.append(dict(anonymous_row=sample, category=c, sign=request, levels=[lo,hi-1],
                                              signs=signs, grades=grades, valid=licensed_flags.tolist(),
                                              at_AB=at_anchor, at_ABC=at_full,
                                              fitted_confidence={str(len(mask)): [round(float(expit(rank[mask][f])),5)
                                                              for f in mask] for mask in MASKS}))
                    for event in query_events:
                        cat["queries_" + event] += 1
                        pos = {"miss":0, "miss_unlicensed":1, "query_risk_missed":2}[event]
                        labels_by_visit[sample, pos] = 1
                        labels_by_visit[sample, 3+request*3+pos] = 1
                    for level in checkpoint:
                        for m in (3,7):
                            winner = int(actual[m][level]) if level <= 1000 else -1
                            ct = cross_rates.setdefault(f"{level}/{m}", Counter())
                            ct[tag(row,winner,c,request)] += 1
                            ct["assigned"] += 1
                            if request == 1 and winner >= 0 and licensed_flags[winner]:
                                ct["supported_positive"] += 1
            mis = np.flatnonzero(any_bad[0] & ~any_bad[1])
            if len(mis): aggregate["visit_risk_missed_any_level"] += 1
            if 950 in mis: aggregate["visit_risk_missed_at950"] += 1
            for g, label in enumerate(("exact","closure")):
                for level in checkpoint:
                    if level <= 1000 and any_bad[g, level]:
                        level_risk[label][str(level)] += 1
                unsafe = np.flatnonzero(any_bad[g])
                last[label][sample] = unsafe[-1]+1 if unsafe.size else 0
            if last["exact"][sample] > last["closure"][sample]:
                aggregate["visit_entrance_undershoot"] += 1
        per_query = {k: dict(v) for k,v in removed.items()}
        all_queries = sum(removed.values(), Counter())
        events = ["miss", "miss_unlicensed", "query_risk_missed"]
        summary = {}
        for i, key in enumerate(events):
            k = int(labels_by_visit[:, i].sum())
            summary[key] = {"visits": k, "n": n, "visit_wilson": empirical_wilson(k,n),
                            "queries": all_queries["queries_"+key],
                            "negative_visits": int(labels_by_visit[:,3+i].sum()),
                            "positive_visits": int(labels_by_visit[:,6+i].sum())}
        result = {"visit_and_query": summary, "query_counts_by_category_and_sign": per_query,
                  "family_partial": dict(aggregate), "rates": cross_rates,
                  "cut_rank": {k: int(np.sort(v)[368]) for k,v in last.items()} if part=="calibration" else {},
                  "direct_risk_at": {q: {str(j): level_risk[q][str(j)] for j in checkpoint} for q in last},
                  "suffix_risk_at": {q: {str(j):int((v > j).sum()) for j in checkpoint} for q,v in last.items()}}
        blocks[name] = result
    return {"n": len(records), "models": blocks, "first_unsafe_omissions": cases}


def locked_sources():
    for filename in ("design.sha256", "fit.sha256"):
        for line in (HERE/filename).read_text().splitlines():
            hexdigest, name = line.split("  ", 1)
            if sha256((HERE/name).read_bytes()).hexdigest() != hexdigest:
                raise ValueError("Frozen source mismatch: " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="patrol-v3.0.0/studies/reachable_rgb_handover")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    locked_sources()
    model = json.loads((HERE/"fitted.json").read_text())
    records = rows(args.inputs/"calibration_values.jsonl")
    assert len(records)==378
    calibration = analyze("calibration", records, model, {})
    cutoffs = {k:v["cut_rank"] for k,v in calibration["models"].items()}
    test_rows = rows(args.inputs/"test_values.jsonl")
    assert len(test_rows)==379
    evaluation = analyze("evaluation", test_rows, model, cutoffs)
    output = {"category_order":["chair", "sofa", "toilet"], "cutoffs":cutoffs,
              "calibration":calibration, "evaluation":evaluation}
    with args.output.open("x") as out:
        json.dump(output, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
