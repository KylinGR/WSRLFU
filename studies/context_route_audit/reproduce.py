"""Reproduce both visual writers and audit the saved physical-graph results without networking."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REQUIRED = {"calibration": "4d1844b16a0bd158a21ddf025888a6eba4220668c83bc9b6a03deb0e35c56632",
            "test": "3488f1f36c726359ff0aafb4f559b10494d004fa513237748370a12336a50b8a"}
COMPILER = "5fe921e93bc5a0414413b1fff144e944d09629cfbfe7e5770012923050743322"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def file_match(left, right):
    if fingerprint(left) != fingerprint(right):
        raise RuntimeError(f"Output mismatch for {right.name}")


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(script), *map(str, args)], env=env, check=True)


def expected_rows(record):
    return {key: val for key, val in record.items() if key != "seconds"} if isinstance(record, dict) else record


def verify_study(args):
    bundled = HERE/"public_inputs"
    data = args.inputs if args.inputs else bundled
    for part, expected in REQUIRED.items():
        if fingerprint(data/f"{part}_values.jsonl") != expected:
            raise RuntimeError("Unexpected ARKit numerical input: " + part)
    with TemporaryDirectory(prefix="context-route-check-") as folder:
        work = Path(folder)
        fit = work/"fitted.json"
        run(HERE/"fit_writer.py", fit)
        base = json.loads((HERE/"fitted.json").read_bytes())
        fresh = json.loads(fit.read_bytes())
        import numpy as np
        # Upstream BLAS builds can return slightly different L-BFGS coefficients.
        # Results are evaluated from the exact prospectively locked model below.
        for key in ("multi","local"):
            for field in ("training_events","licensed_training_events","features"):
                assert base[key][field] == fresh[key][field]
            if not np.allclose(base[key]["weights"], fresh[key]["weights"], atol=5e-4, rtol=0):
                raise RuntimeError("Refitted coefficients differ materially: " + key)
        run(HERE/"evaluate.py",data,work/"results_complete.json")
        file_match(work/"results_complete.json",HERE/"results_complete.json")
        run(HERE/"safe_audit.py",data,work/"access_check.json")
        file_match(work/"access_check.json",HERE/"access_check.json")
        # Re-evaluate every claimed omission against the source-verified checks.
        run(HERE/"inspect_failures.py",data/"test_values.jsonl",work/"examples.json")
        file_match(work/"examples.json",HERE/"examples.json")
        for name in ("rows.jsonl", "run.json"):
            shutil.copyfile(HERE/"topology"/name,work/name)
        run(HERE/"topology"/"summarize.py",work)
        file_match(work/"summary.json", HERE/"topology"/"summary.json")
        if args.matterport:
            compiler = args.compiler or HERE.parent/"route_witness_audit"/"compiler.py"
            if not compiler.exists():
                compiler=HERE/"public_inputs"/"compiler.py"
            if fingerprint(compiler) != COMPILER:
                raise RuntimeError("Unexpected historical graph compiler")
            computed=work/"native-topology"
            run(HERE/"topology"/"benchmark.py", "--source",args.matterport,
                "--historical-compiler",compiler,"--output",computed)
            run(HERE/"topology"/"summarize.py",computed)
            def stripped(path):
                lines=[json.loads(x) for x in path.read_text().splitlines()]
                for line in lines:
                    for method in ("full","projected","branch","fixed","envelope"):
                        line[method]=expected_rows(line[method])
                return lines
            if stripped(computed/"rows.jsonl")!=stripped(HERE/"topology"/"rows.jsonl"):
                raise RuntimeError("Recompiled per-building costs, states, or censoring differ")
        print("Writer refit, both RGB analyses, both citation examples and all registered graph tables matched.")
        return max(max(abs(float(x)-float(y)) for x,y in zip(base[k]["weights"],fresh[k]["weights"])) for k in ("local","multi"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,help="Optional path to v3 anonymized ARKit second-view numerical records")
    parser.add_argument("--matterport",type=Path,help="Optional pinned official connectivity checkout to run all graph algorithms from source")
    parser.add_argument("--compiler",type=Path,help="Historical graph compiler to use with --matterport")
    print("Maximum refit-coefficient difference:",verify_study(parser.parse_args()))
