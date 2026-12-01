"""Rebuild Go2 deadline choices and curved permission values from verified simulation records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from reproduce_what_can_wait import compare, digest

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
SCHEDULED = "go2_scheduled_evidence"
CURVED = "curved_patrol_permissions"


def acquire(dest, cache, override):
    spec = json.loads((ROOT / "COMMITMENT_OBSERVATIONS.json").read_bytes())
    cache.mkdir(exist_ok=True, parents=True)
    archive = override or cache / spec["filename"]
    if not archive.exists() and override is None:
        url = f"https://github.com/KylinGR/WSRLFU/releases/download/{spec['tag']}/{spec['filename']}"
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
            part=Path(f.name)
        try:
            subprocess.run(["curl","-q","-fLsS","--retry","4","--output",str(part),url],check=True)
            if digest(part)!=spec["sha256"]:
                raise ValueError("The public observation archive did not match its release digest")
            part.replace(archive)
        finally:
            part.unlink(missing_ok=True)
    if archive.stat().st_size!=spec["byte_size"] or digest(archive)!=spec["sha256"]:
        raise ValueError("Observation archive does not match the public release")
    with ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(spec["members"]) or set(names)!=set(spec["members"]):
            raise ValueError("Unexpected observation archive members")
        for name in names:
            p=Path(name)
            if p.parts[:3] not in (("studies",SCHEDULED,"native"),("studies","priced_archive_patrol","native")) or ".." in p.parts or p.suffix!=".json":
                raise ValueError("Invalid observation path")
            raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=spec["members"][name]:
                raise ValueError(f"Observation digest mismatch at {name}")
            output=dest/p
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_bytes(raw)
    return dict(members_verified=len(names), archive_sha256=spec["sha256"])


def run(script,*args):
    subprocess.run([sys.executable,str(script),*map(str,args)],check=True,
                   env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})


def stage(source,to):
    for path in source.iterdir():
        if path.is_file():
            target=to/path.name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)


def curved(work):
    for name in (CURVED,"sequence_policy_audit","archive_permission_value","modern_robust_comparator"):
        stage(STUDIES/name,work/"studies"/name)
    dest=work/"curved-results"
    run(work/"studies"/CURVED/"reproduce.py","--out",dest)
    return dict(reference_comparisons=json.loads((dest/"reproduction.json").read_bytes()),
                independent=json.loads((dest/"verification.json").read_bytes()))


def scheduled(work,physics,workers):
    scripts=STUDIES/SCHEDULED
    native=work/"studies"/SCHEDULED/"native"
    out=work/"scheduled-results"
    out.mkdir()
    for cmd,mode,expected,extra in (
        ("score.py","freeze","frozen.json",[]),
        ("score.py","score","results.json",["frozen.json"]),
        ("generalize.py","register","offgrid_frozen.json",[]),
        ("generalize.py","evaluate","offgrid_results.json",["offgrid_frozen.json","--out"]),
    ):
        args=[out/a if a.endswith(".json") else a for a in extra]
        run(scripts/cmd,mode,native,*args,out/expected)
        compare(json.loads((scripts/expected).read_bytes()),json.loads((out/expected).read_bytes()),expected)
    checks={}
    for grid,flags in (("verification",[]),("offgrid_verification",["--offgrid"])):
        mode=[] if physics else ["--recorded-only"]
        run(scripts/"verify.py",native,out/(grid+".json"),"--workers",workers,*flags,*mode)
        actual=json.loads((out/(grid+".json")).read_bytes())
        reference=json.loads((scripts/(grid+".json")).read_bytes())
        if not physics:
            if actual["cold_physics"] != {"run": False}:
                raise ValueError("Unexpected native audit mode")
            reference["cold_physics"] = {"run": False}
        compare(reference,actual,grid)
        checks[grid]=actual
    return dict(rebuilt=["frozen.json","results.json","offgrid_frozen.json","offgrid_results.json"],
                full_native_rerender_requested=physics,audits=checks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("curved","scheduled","patrol"))
    p.add_argument("--work",type=Path,required=True,help="An empty reconstruction directory")
    p.add_argument("--cache",type=Path,default=Path.home()/".cache"/"wsrlfu-v9")
    p.add_argument("--asset",type=Path,help="Previously downloaded v9 Go2 observation ZIP")
    p.add_argument("--physics",action="store_true",help="Additionally re-integrate the 75 audit routes with installed Go2 assets")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):p.error("--work must be empty")
    if sys.flags.optimize:p.error("Run standard Python with assertions enabled.")
    record=acquire(work,args.cache.resolve(),args.asset)
    if args.mode in ("curved","patrol"):
        record["curved"]=curved(work)
    if args.mode in ("scheduled","patrol"):
        record["scheduled"]=scheduled(work,args.physics,args.workers)
    (work/"v9_verification.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    print(f"Reconstruction verified: {work / 'v9_verification.json'}")


if __name__=="__main__":
    main()
