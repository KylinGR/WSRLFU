"""Rebuild scoped and permanently compressed HSR visual memories from the public robot source."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

from reproduce_what_can_wait import compare,digest
from reproduce_hsr_read_write import source as obchange_archive

ROOT=Path(__file__).resolve().parent
STUDIES=ROOT/"studies"
DINO_REV="ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO={"config.json":"1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
      "model.safetensors":"ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"}


def execute(script,*args,interpreter=None):
    subprocess.run([interpreter or sys.executable,str(script),*map(str,args)],check=True,
                   env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                        "PYTHONDONTWRITEBYTECODE":"1"})


def weights(cache,existing):
    path=existing or cache/"dinov2-small"/DINO_REV
    path.mkdir(exist_ok=True,parents=True)
    for name,expected in DINO.items():
        f=path/name
        if not f.is_file() and not existing:
            with tempfile.NamedTemporaryFile(dir=path,delete=False) as holder:
                temp=Path(holder.name)
            try:
                url=f"https://huggingface.co/facebook/dinov2-small/resolve/{DINO_REV}/{name}"
                subprocess.run(["curl","-q","-fLsS","--retry","4","--output",str(temp),url],check=True)
                if digest(temp)!=expected:raise ValueError(f"Incorrect upstream file {name}")
                temp.replace(f)
            finally:
                temp.unlink(missing_ok=True)
        if digest(f)!=expected:raise ValueError(f"Wrong frozen encoder file {name}")
    return path


def verify(source,reconstruction,*fields):
    a=json.loads(source.read_bytes());b=json.loads(reconstruction.read_bytes())
    if fields:
        for k in fields:compare(a[k],b[k],k)
    else:compare(a,b,source.name)
    return digest(reconstruction)


def source(args):
    w=args.v9_hsr_work or args.work/"hsr-source"
    if not args.v9_hsr_work:
        flags=["--obchange-zip",args.obchange_zip] if args.obchange_zip else []
        execute(ROOT/"reproduce_hsr_read_write.py","all","--work",w,"--cache",args.cache/"hsr",*flags)
    proof=json.loads((w/"verification.json").read_bytes())
    if proof.get("status")!="passed":raise ValueError("Missing verified HSR reconstruction")
    trace=w/"closed"/"traces.json.gz"
    if digest(trace)!=proof["closed_loop_trace_sha256"]:raise ValueError("Changed original decision trace")
    return w,trace


def memory(args,w,prior):
    study=STUDIES/"hsr_partial_appearance"; closed=w/"closed";visual=w/"visual";geometry=visual/"current_geometry"
    state=args.work/"appearance";state.mkdir()
    trace=state/"conditional.json.gz";logs={}
    def check(name):
        logs[name]=verify(study/name,state/name)
    execute(study/"run.py",closed,visual,geometry,prior,trace,state/"results.json")
    check("results.json")
    execute(study/"audit.py",closed,visual,geometry,trace,prior,state/"verification.json")
    check("verification.json")
    for name in ("permanent","quantized"):
        path=state/(name+".json.gz");dest=state/(name+"_results.json")
        execute(study/(name+".py"),"acquire",closed,visual,geometry,prior,path)
        execute(study/(name+".py"),"score",visual,path,dest)
        check(dest.name)
    execute(study/"representation_audit.py",closed,visual,geometry,prior,state/"permanent.json.gz",state/"quantized.json.gz",state/"representation_verification.json")
    check("representation_verification.json")
    execute(study/"archive_sizes.py",closed,visual,geometry,state/"archive_sizes.json")
    check("archive_sizes.json")
    execute(study/"ambiguity.py",closed,visual,geometry,prior,state/"ambiguity_results.json")
    check("ambiguity_results.json")
    execute(study/"progressive.py",closed,visual,geometry,prior,state/"progressive_results.json")
    check("progressive_results.json")
    execute(study/"codec_ablation.py",closed,visual,geometry,prior,state/"codec_ablation_results.json")
    check("codec_ablation_results.json")
    execute(study/"ambiguity_wire.py",closed,visual,geometry,prior,state/"wire_results.json",state/"wire_witnesses.gz")
    check("wire_results.json")
    archive_cache=args.cache/"hsr"
    archive_cache.mkdir(parents=True,exist_ok=True)
    original=obchange_archive(archive_cache,args.obchange_zip)
    execute(study/"verify_wire.py",original,visual,prior,state/"wire_results.json",state/"wire_witnesses.gz",
            state/"wire_verification.json")
    check("wire_verification.json")
    p=STUDIES/"hsr_write_uncertainty"
    execute(p/"analyze.py",prior,state/"uncertainty.json")
    logs["uncertainty.json"]=verify(p/"results.json",state/"uncertainty.json")
    return logs


def pretrained(args,w):
    s=STUDIES/"hsr_pretrained_receipts";work=args.work/"pretrained";work.mkdir()
    visual=w/"visual";encoded=work/"features";sealed=encoded/"seals"
    model=weights(args.cache,args.dino_weights)
    for channel in ("proposals","cards"):
        execute(s/"encode.py",channel,visual,model,encoded,interpreter=args.encoder_python)
    execute(s/"compare.py","seal",visual,encoded,sealed)
    dest=work/"results.json"
    execute(s/"compare.py","evaluate",visual,sealed,dest)
    hexdigest=verify(s/"results.json",dest,"by_room","native_results")
    expected=json.loads((s/"results.json").read_bytes())
    generated=json.loads(dest.read_bytes())
    same_seals = (expected["sealed_decision_sha256"] == generated["sealed_decision_sha256"])
    record = dict(result_sha256=hexdigest, all_room_and_overall_counts_match=True,
                  identical_float_decision_files=same_seals, model_revision=DINO_REV,
                  weights_sha256=DINO["model.safetensors"])
    if args.mode in ("learned", "both"):
        if not same_seals:
            raise ValueError("Learned certificates require matching optical decision seals. "
                             "Use the pinned GPU encoder environment described in the guide.")
        learned = STUDIES / "hsr_learned_partial"
        learned_scores = work / "learned_results.json"
        execute(learned / "experiment.py", visual, encoded, learned_scores)
        record["learned_certificates_sha256"] = verify(learned / "results.json", learned_scores)
        checked = work / "learned_verification.json"
        execute(learned / "audit.py", visual, encoded, learned_scores, checked)
        record["learned_independent_checks_sha256"] = verify(learned / "verification.json", checked)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("memory","pretrained","learned","both"));p.add_argument("--work",type=Path,required=True)
    p.add_argument("--v9-hsr-work",type=Path,help="Use an earlier completed public HSR reconstruction for the raw source inputs")
    p.add_argument("--cache",type=Path,default=Path.home()/".cache"/"wsrlfu-v10")
    p.add_argument("--obchange-zip",type=Path)
    p.add_argument("--encoder-python",default=sys.executable,help="Python with CUDA PyTorch and Transformers for the pretrained control")
    p.add_argument("--dino-weights",type=Path,help="Directory with the original fixed model weights")
    args=p.parse_args();args.work=args.work.resolve();args.work.mkdir(exist_ok=True,parents=True)
    if any(args.work.iterdir()) or sys.flags.optimize:p.error("Use a new work directory and regular Python.")
    w,prior=source(args)
    record={"source_trace_sha256":digest(prior)}
    if args.mode in ("memory","both"):record["memory"]=memory(args,w,prior)
    if args.mode in ("pretrained","learned","both"):record["pretrained"]=pretrained(args,w)
    (args.work/"appearance_verification.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("Appearance checks completed.")


if __name__=="__main__":
    main()
