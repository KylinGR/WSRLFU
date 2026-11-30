"""Describe all evaluation citation omissions with insufficient support, including implied existential truth."""
import argparse
import json
from pathlib import Path
from scipy.special import expit
from writer import HERE, MASKS, licensed, priority, rows


def audit(data, params):
    examples = []
    for key, r in enumerate(data):
        for c in range(3):
            gold = [x[c] for x in r["gold"]]
            sign = [x[c] for x in r["channels"]["context"]["sign"]]
            grade = [x[c] for x in r["channels"]["context"]["grade"]]
            prob = {len(mask): [round(float(expit(priority(r, f, c, mask, "contextual", params))), 8)
                                for f in mask] for mask in MASKS}
            for requested in (0, 1):
                bands = []
                levels = sorted({0, 1001, *(v+1 for v in grade if 0 <= v <= 1000)})
                for lo, hi in zip(levels, levels[1:]):
                    choices = []
                    for size in (2, 3):
                        eligible = [f for f in range(size) if sign[f] == requested and grade[f] >= lo]
                        choices.append(max(eligible, key=lambda f: (priority(r, f, c, MASKS[size-2], "contextual", params), -f)) if eligible else None)
                    small,big = choices
                    if big in (0,1) and big != small and not licensed(r,big,c,requested):
                        bands.append([lo, hi-1, small, big])
                if bands:
                    examples.append(dict(partition_index=key, category=c, requested=requested,
                                         gold=gold, signs=sign, grades=grade, bands=bands,
                                         predicted_licensing_by_mask=prob,
                                         true_somewhere=requested in gold))
    return examples


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("test_file",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    out=audit(rows(a.test_file),json.loads((HERE/"fitted.json").read_text()))
    with a.output.open("x") as f:
        json.dump(out,f,indent=2,sort_keys=True)
        f.write("\n")
