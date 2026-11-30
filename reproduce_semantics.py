"""Run all three independent R16 numerical studies in a fresh offline scratch directory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ISSUE = "issued_semantic_claims"
ORDER = "order_compiler"
CONTEXT = "context_route_audit"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(script), *map(str,args)], cwd=script.parent, check=True, env=env)


def verify(left,right):
    if digest(left)!=digest(right):
        raise RuntimeError("Rebuilt file differs from the registered copy: " + right.name)


def check_manifest():
    for line in (ROOT/"SHA256SUMS-SEMANTICS").read_text().splitlines():
        target,name=line.split("  ",1)
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT) or digest(path)!=target:
            raise RuntimeError("Release file mismatch: "+name)


def prepare(work):
    data=work/"studies"
    shutil.copytree(ROOT/"r16_prerequisites",data)
    for study in (ISSUE,ORDER):
        shutil.copytree(ROOT/"studies"/study, data/study)
    # Reuse already public, frozen second-recording inputs for the old-policy comparison.
    for part in ("calibration","test"):
        name=part+"_values.jsonl"
        shutil.copyfile(ROOT/"studies"/CONTEXT/"public_inputs"/name,data/"reachable_rgb_handover"/name)
    (data/ISSUE/"observer.joblib").symlink_to("../reachable_rgb_handover/observer.joblib")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",type=Path,help="Optionally reconstruct the locked split from the checked official metadata CSV.")
    parser.add_argument("--matterport",type=Path,help="Optional official connectivity checkout for fresh graph solves.")
    parser.add_argument("--prepare-source",type=Path,help="Prepare a brand-new private working directory for optional original image reconstruction, then exit.")
    a=parser.parse_args()
    check_manifest()
    if a.prepare_source:
        a.prepare_source.mkdir(parents=True,exist_ok=False)
        prepare(a.prepare_source.resolve());print(a.prepare_source.resolve());return
    wd=ROOT/"studies"/CONTEXT
    run(wd/"reproduce.py",*(["--matterport",a.matterport.resolve()] if a.matterport else []))
    with TemporaryDirectory(prefix="three-semantic-checks-") as tmp:
        scratch=Path(tmp);prepare(scratch)
        data=scratch/"studies";i=data/ISSUE;o=data/ORDER;refi=ROOT/"studies"/ISSUE;refo=ROOT/"studies"/ORDER
        for name in ("authorization.json","authorization.sha256","results.json","audit.json"):
            (i/name).unlink()
        for name in ("results.json","audit.json","paired_summary.json"):
            (o/name).unlink()
        run(i/"study.py","authorize")
        for name in ("authorization.json","authorization.sha256"):
            verify(i/name,refi/name)
        run(i/"study.py","evaluate");verify(i/"results.json",refi/"results.json")
        run(i/"audit.py","--v3",data/"reachable_rgb_handover","--output",i/"audit.json")
        verify(i/"audit.json",refi/"audit.json")
        run(o/"test_orders.py","evaluate");verify(o/"results.json",refo/"results.json")
        run(o/"paired_summary.py");verify(o/"paired_summary.json",refo/"paired_summary.json")
        run(o/"audit.py",i/"test_values.jsonl","--output",o/"audit.json")
        verify(o/"audit.json",refo/"audit.json")
        if a.metadata:
            reg=scratch/"registry_audit.json"
            run(i/"audit_registry.py","--metadata",a.metadata.resolve(),
                "--old",data/"reachable_rgb_handover"/"registry.json",
                "--training",data/"learned_view_evidence"/"registry.json","--output",reg)
            verify(reg,refi/"registry_audit.json")
        audit=json.loads((i/"audit.json").read_text())
        print("Groups authorized against a 10% conditional error requirement:",audit["groups_authorized"],"/ 18")
        print("All-admissible held-out outcomes:",audit["partitions"]["test"]["policies"]["all_admissible"])
        order=json.loads((o/"audit.json").read_text())
        print("Truth-equivalent wording pairs with identical compiled service, receipts and purchases:",order["registered_jobs"])
        print("All original and independent numerical checks matched.")


if __name__=="__main__":main()
