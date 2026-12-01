"""Recompute the hidden-clock learner, tariff sweep and deterministic permission study from v9 source rows."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from reproduce_commitment import acquire
from reproduce_what_can_wait import compare


def run(args):
    work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):raise ValueError("Use an empty work directory")
    record=acquire(work,args.cache.resolve(),args.asset)
    studies=work/"studies"
    needed={"archive_permission_value":["run.py"],"sequence_policy_audit":["evaluate.py"],
            "modern_robust_comparator":["plans.py"],"curved_patrol_permissions":["study.py","fit.json"],
            "go2_scheduled_evidence":["score.py"]}
    for study,names in needed.items():
        target=studies/study;target.mkdir(exist_ok=True)
        for name in names:shutil.copy2(ROOT/"studies"/study/name,target/name)
    s=studies/HERE.name
    s.mkdir()
    for suffix in ("*.py","*.md","*.sha256"):
        for f in HERE.glob(suffix):shutil.copy2(f,s/f.name)
    native=studies/"go2_scheduled_evidence"/"native"
    result=work/"scored";result.mkdir()
    train=result/"training.json";trace=result/"issued_choices.npz"
    commands=[["tariffs.py","fit",native,train],["tariffs.py","test",native,result/"tariff_results.json","--frozen",train],
              ["online.py","run",native,train,trace],["online.py","score",native,trace,result/"online_results.json"],
              ["deterministic.py","fit","--out",result],["deterministic.py","test","--out",result],
              ["slack.py",native,train,result/"transfer_results.json"],["exact.py",native,train,result/"exact_results.json"],
              ["receipt_age.py",native,result/"receipt_age_results.json"],
              ["expiry.py",native,result/"receipt_age_results.json",result/"expiry_results.json"],
              ["check_expiry.py",native,result/"expiry_results.json",result/"expiry_verification.json"],
              ["verify.py",native,result,trace]]
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
    for command in commands:
        subprocess.run([sys.executable,str(s/command[0]),*map(str,command[1:])],check=True,env=env)
    files=sorted(p.name for p in result.glob("*.json"))
    for name in files:
        want=json.loads((HERE/name).read_bytes());actual=json.loads((result/name).read_bytes())
        compare(want,actual,name)
    record.update(scored_files=files,verification=json.loads((result/"verification.json").read_bytes()))
    (work/"learning_reproduction.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("All learning, sensitivity and deterministic checks reproduced.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--asset",type=Path,help="Certified WSRLFU-v9-go2-outcomes.zip, otherwise obtained from its public tag")
    parser.add_argument("--cache",type=Path,default=Path.home()/".cache"/"wsrlfu-v9")
    if sys.flags.optimize:parser.error("Reproduction needs ordinary Python with assertions enabled.")
    run(parser.parse_args())
