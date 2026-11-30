"""Post-assessment layout-paired uncertainty at the registered 7/8 operating prior."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json
import numpy as np
from plan import file_rows

HERE = Path(__file__).resolve().parent
LABELS = ("loss", "time", "correct", "wrong", "omit")
SEED, REPEATS = 17660021, 20000


def values(record, signed):
    truth = record["c"]
    if not record["ok"]:
        raise AssertionError("Handle a failed route as a separate status")
    category = 4 if signed < 0 else 2 if record["eligible"] and signed == truth else 3
    result = np.zeros(len(LABELS))
    result[category] = 1
    result[1] = record["seconds"]
    result[0] = result[1] + (0, 0, 0, 180, 90)[category]
    return result


def main():
    rows, profiles = file_rows("test")
    table = {(r["i"], r["g"], r["c"], r["p"]): r for r in rows}
    rules = json.loads((HERE / "fit_plans.json").read_bytes())["hidden/0.875/180"]["plans"]
    rules["path"] = json.loads((HERE / "path_plans.json").read_bytes())["hidden/0.875/180"]
    summaries = defaultdict(lambda: np.zeros((60, len(LABELS))))
    counts = defaultdict(Counter)
    grouped = defaultdict(Counter)
    for i, gate, truth, phase in product(range(60), range(2), range(2), range(6)):
        wt = (.875 if truth else .125) / 12
        bypath = {p: r for p in ("pass", "wait", "descend", "s_pass", "s_wait", "s_descend")
                  for r in [table[i, gate, truth, p]]}
        for method, rule in rules.items():
            side = bypath["s_pass"]["side"] if rule["root"] == "side" else 0
            nxt = rule["side"][str(side)]
            r = bypath[nxt["path"]]
            y = r["obs"][phase]
            signed = nxt["terminal"].get(f"0/{y}", {"label": -1})["label"]
            v = values(r, signed)
            summaries[method][i] += wt * v
            if method == "partial":
                state = LABELS[2 + np.argmax(v[2:])]
                counts[str(truth)][state] += 1
                grouped[profiles[phase]][f"{truth}/{state}"] += 1
                summaries["accept_every_named"][i] += wt * values(r, y if r["eligible"] else -1)
                summaries["pass_and_omit"][i] += wt * values(bypath["pass"], -1)
    assert all(sum(v.values()) == 720 for v in counts.values())
    rng = np.random.default_rng(SEED)
    strata = [np.arange(h, 60, 3) for h in range(3)]
    indices = np.column_stack([rng.choice(s, (REPEATS, len(s)), replace=True) for s in strata])
    def interval(vec):
        ci = np.quantile(vec[indices].mean(axis=1), [.025, .975])
        return {"estimate": float(vec.mean()), "ci95": ci.tolist()}
    result = {
        "bootstrap": {"unit": "whole layout, stratified by floor height; all 2 wings x 2 classes x 6 camera profiles travel together",
                      "repeats": REPEATS, "seed": SEED,
                      "scope": "descriptive, conditional on fixed 18-layout fit, chosen six profiles and specified operating prior"},
        "primary": {key: interval(summaries["partial"][:,j]) for j,key in enumerate(LABELS)},
        "comparators": {k: {"loss": interval(v[:,0]), "loss_minus_partial": interval(v[:,0]-summaries["partial"][:,0])}
                        for k,v in summaries.items()},
        "counts_by_true_class": dict(counts), "signed_status_counts_by_profile_and_true_class": dict(grouped),
    }
    (HERE / "paired.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
