"""Post-hoc distinction between a common maximizer and a fixed tie-broken output."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from certificate import distance, features, model, TRAIN

BASE = Path(__file__).resolve().parent
MODES = ("full", "separate", "separate_identity", "shared")
RULES = ("weak", "tie_broken")

def bounds(early, late, opened, mode):
    shared = mode in ("full", "shared") or (mode == "separate_identity" and early == late)
    a, b = (early-late, late-early) if shared else (early, late)
    base = sum(opened.get(i) == 1 for i in a) - sum(opened.get(i) == 1 for i in b)
    return base - sum(opened.get(i) is None for i in b), base + sum(opened.get(i) is None for i in a)

def eligible(interval, preferred, rule):
    lo, hi = interval
    if rule == "weak":
        return tuple(i for i, ok in enumerate((lo >= 0, hi <= 0)) if ok)
    return tuple(i for i, ok in enumerate((lo > 0 or (lo == 0 and preferred == 0),
                                            hi < 0 or (hi == 0 and preferred == 1))) if ok)

def solve(early, late, cells, preferred, mode, rule):
    known = {}
    both = early & late
    union = early | late
    for key in sorted(union, key=lambda i: (i in both, i)):
        if mode != "full" and eligible(bounds(early, late, known, mode), preferred, rule):
            break
        known[key] = cells[key]
    certified = eligible(bounds(early, late, known, mode), preferred, rule)
    max_known = {i: cells[i] for i in union}
    full_set = eligible(bounds(early, late, max_known, mode), preferred, rule)
    assert bool(certified) == bool(full_set)
    assert set(certified) <= set(full_set)
    return bool(certified), len(known), full_set

def run(path):
    path = Path(path)
    raw = path.read_bytes()
    rows = json.loads(raw)
    ids, metadata, readings, refs = model(rows)
    cells = [None if val and not ref else int(bool(val) and val == ref) for val, ref in zip(readings, refs)]
    visits = sorted({r["visit"] for r in rows if r["visit"] not in TRAIN})
    by_visit = {n: Counter() for n in visits}
    totals = Counter()
    for row in rows:
        name = row["visit"]
        if name in TRAIN or not row["menu"]:
            continue
        stats = Counter(tickets=1)
        menu = row["menu"]
        supports = []
        for candidate in menu:
            f = features(candidate)
            order = sorted(range(len(ids)), key=lambda j: (distance(f, metadata[j]), ids[j]))
            supports.append(set(order[:16]))
        early, late = supports
        pref = int(menu[1]["range"] < menu[0]["range"])
        at_full = {}
        for mode in MODES:
            at_full[mode] = {}
            for rule in RULES:
                ok, n, robust = solve(early, late, cells, pref, mode, rule)
                stats[f"{mode}_{rule}_certified"] += int(ok)
                stats[f"{mode}_{rule}_reads"] += n
                at_full[mode][rule] = robust
        weak, tie = at_full["full"]["weak"], at_full["full"]["tie_broken"]
        assert at_full["shared"] == at_full["full"] and set(tie) <= set(weak)
        if not weak:
            stats["different_strict_winners"] += 1
        elif not tie:
            stats["weak_only_endpoint_tie"] += 1
        else:
            stats["invariant_tie_broken_winner"] += 1
        if len(weak) == 2:
            stats["both_weak_for_all_completions"] += 1
        for mode in MODES:
            if at_full[mode]["weak"] and not at_full[mode]["tie_broken"]:
                stats[f"{mode}_weak_only"] += 1
        by_visit[name].update(stats)
        totals.update(stats)
    return dict(analysis="Post-hoc, after registered K16 model evaluation", model="latent accuracy of historically emitted reports without references", measurement_sha256=hashlib.sha256(raw).hexdigest(), totals=dict(sorted(totals.items())), visits={v:dict(sorted(c.items())) for v,c in by_visit.items()})

if __name__ == "__main__":
    out = run(BASE/"measurements.json")
    (BASE/"weak_optimality.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(json.dumps(out["totals"],sort_keys=True))
