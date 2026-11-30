"""Recompute the imperfect camera experiment with an optional two-archive RGB audit."""
import argparse
import ast
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
NAME = "imperfect_terminal_camera"
LOCKS = {"sensor_lock.json": "12aa79ae1a5ee74399e6a72e2868893bbb442c5efe63e3acd5c572cbacb588bf",
         "assessment_lock.json": "13973273dae8234f3132d559c5cf838b2cb612c29b4b0111d8946e3cddb86b3d"}
BRANCHES = "55a7462203fd411528e2d517f3aa847d196668ac1f5455a519356fe2f1aec642"
NATIVE = [
    ("rgb_alias_patrol", "fixed_optics", "3016e8045e015e83f19550786075c753ff2f003c8b6162be5a52be7902b33faf"),
    ("rgb_alias_option", "direct", "eb6d8666b34425e4dc472cb4a299f4453579f6b33b986672aab47a3d0858ba62"),
]
SOURCE = {
    "onboard_visual_patrol_pilot/atrium.py": "6b4958be676a0a1592bb763361263d263a7aeac3d346da35a1af1aea75f9a1fb",
    "transfer_window/apparatus.py": "f9b7937ff44c7674adc0a78e27c9634fa8feaf4157ac82a3e1fe2591615bb165",
    "window_belief_search/optics.py": "d55c3962ca14dd219f72ec27a60035d0ee56e2c3ff8c3868097b6e353ea1ddff",
}
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or different registered input: {path}")


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a, float) and isinstance(b, (float,int)):
        return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-9)
    return a == b


def run(folder, *args):
    cmd = [sys.executable, *args]
    result = subprocess.run(cmd, cwd=folder, env=ENV, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed\n{result.stdout}\n{result.stderr}")


def load_study(public, dest):
    dest.mkdir(parents=True)
    for file in public.iterdir():
        if file.suffix == ".gz":
            (dest / file.stem).write_bytes(gzip.decompress(file.read_bytes()))
        elif file.is_file():
            shutil.copy2(file, dest / file.name)
    for name, registered in LOCKS.items():
        verify(dest/name, registered)
        for fname, sha in json.loads((dest/name).read_bytes())["files"].items():
            verify(dest/fname, sha)


def extract_native(archive, study, subtree, suffix, hashvalue):
    verify(archive, hashvalue)
    allowed = {"fit_" + suffix, "test_" + suffix}
    selected = 0
    with zipfile.ZipFile(archive) as z:
        for filename in z.namelist():
            parts = Path(filename).parts
            if len(parts) != 4 or parts[0] not in allowed or parts[-1] not in {"cargo.png", "episode.json"}:
                continue
            if any(part in {".", ".."} for part in parts):
                raise ValueError("Unexpected path in archive")
            target = study/subtree/Path(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(filename) as origin, target.open("xb") as out:
                shutil.copyfileobj(origin, out)
            selected += 1
    return selected


def stage_reader(pub_studies, stage):
    # Import the exact pixel-only functions without importing any MuJoCo/ONNX scene code.
    for name, sha in SOURCE.items():
        verify(pub_studies/name, sha)
    def functions(src, names):
        text = src.read_text()
        found = {node.name: ast.get_source_segment(text, node) for node in ast.parse(text).body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
        if found.keys() != set(names):
            raise ValueError("Expected registered optical functions missing")
        return "\n\n".join(found[n] for n in names)
    target = stage/"transfer_window"
    target.mkdir()
    low = functions(pub_studies/"onboard_visual_patrol_pilot/atrium.py", ["observe"])
    front = functions(pub_studies/"transfer_window/apparatus.py", ["crop_masks", "rgb_features", "decode", "preview"])
    (target/"apparatus.py").write_text("import numpy as np\nfrom scipy.ndimage import label, find_objects\n" + low + "\n" + front + "\n")
    (stage/"window_belief_search").mkdir()
    shutil.copy2(pub_studies/"window_belief_search/optics.py", stage/"window_belief_search/optics.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", nargs=2, type=Path, metavar=("LATERAL_ZIP", "DIRECT_ZIP"),
                        help="Rebuild every calibration and assessment camera readout from the original v5 native photos.")
    args = parser.parse_args()
    for line in (ROOT/"SHA256SUMS-IMPERFECT").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        verify(ROOT/rel, sha)
    pub = ROOT/"studies"
    with tempfile.TemporaryDirectory(prefix="imperfect-terminal-camera-") as tmp:
        stage = Path(tmp)/"studies"
        study = stage/NAME
        load_study(pub/NAME, study)
        m = stage/"deferred_receipt_model"
        m.mkdir()
        for name in ["planner.py","domains.py","recourse.py"]:
            shutil.copy2(pub/"deferred_receipt_model"/name, m/name)
        bank = pub/"rgb_alias_option/branch_statistics.json.gz"
        verify(bank, BRANCHES)
        records = json.loads(gzip.decompress(bank.read_bytes()))
        old = stage/"rgb_alias_option"
        old.mkdir()
        for phase in ("fit", "test"):
            write(old/(phase+"_records.json"), records[phase])
        check = {"pixel_recomputed": False}
        if args.pixels:
            stage_reader(pub, stage)
            check["old_archive_entries_read"] = [
                extract_native(path.resolve(), stage, *spec) for path,spec in zip(args.pixels, NATIVE)]
            for phase in ("fit", "test"):
                obs = study/(phase+"_observations.json")
                expected = digest(obs)
                obs.unlink()
                run(study, "acquire.py", phase)
                verify(obs, expected)
            check["pixel_recomputed"] = True
        for name, cmd in [
                ("fit_plans", ["plan.py"]), ("path_plans", ["score.py", "fit-path"]),
                ("results", ["score.py", "test"]), ("independent", ["independent.py"]), ("paired", ["paired.py"])]:
            output = study/(name+".json")
            expected = output.read_bytes()
            output.unlink()
            run(study, *cmd)
            if not equal(json.loads(output.read_bytes()), json.loads(expected)):
                raise ValueError("Recomputed JSON differs: "+name)
            # Training-policy hashes are part of the evaluation lock; identical scientific
            # results can have harmless last-place optimizer differences on other machines.
            if name in {"fit_plans","path_plans"}:
                output.write_bytes(expected)
        r = json.loads((study/"results.json").read_bytes())
        p = json.loads((study/"paired.json").read_bytes())
        q = r["conditions_by_setting"]["hidden/0.875/180"]
        check.update({"calibration_layouts":18,"test_layouts":60,"root":q["partial"]["root"],
                      "minimum_rows":q["min_robust"],"minimum_separate_bound_rows":q["min_ordinary"],
                      "joint_check":r["joint"],"weighted":p["primary"],"unweighted_by_class":p["counts_by_true_class"],
                      "raw_risk_array_match":q["identical_replay"]})
        print(json.dumps(check,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
