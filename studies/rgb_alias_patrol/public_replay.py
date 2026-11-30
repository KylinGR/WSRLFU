"""Offline recomputation from compact branch outcomes and 256-by-192 RGB hashes."""
import argparse
from pathlib import Path
import gzip
import hashlib
import json
from collections import Counter
from itertools import product
import numpy as np
from score import policy, summary

HERE=Path(__file__).resolve().parent


def audited_hash_counts(packets,n):
    counts=Counter()
    for i in range(n):
        for kind in ("initial","front","side"):
            name=str(i)
            group=packets[name]
            four=[group[f"{g}_{c}"][kind] for g,c in product(range(2),range(2))]
            valid=all(x is not None for x in four)
            counts[kind+"_all_acquired"]+=int(valid)
            if valid:
                counts[kind+"_four_equal"]+=int(len(set(four))==1)
                counts[kind+"_cargo_pairs_equal"]+=int(four[0]==four[1] and four[2]==four[3])
                counts[kind+"_shutter_pairs_differ"]+=int(four[0]!=four[2] and four[1]!=four[3])
    return dict(counts)


def run(folder=HERE):
    p=folder/"public_inputs.json.gz"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==(folder/"public_inputs.sha256").read_text().split()[0]
    with gzip.open(p,"rt") as f:
        packed=json.load(f)
    policies={k:policy(packed["fit"],k=="sighted") for k in ("blind","sighted")}
    expected=json.loads((folder/"public_expected.json").read_text())
    r=summary(packed["test"],policies,60)
    result=dict(contrasts=r["contrasts"],means=r["means"],counts=r["counts"],policies=policies,
                optical_hashes=audited_hash_counts(packed["hashes"],60))
    assert result==expected,"recomputed data differ"
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    result=run()
    text=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.json:
        args.json.write_text(text)
    print(text)


if __name__=="__main__":
    main()
