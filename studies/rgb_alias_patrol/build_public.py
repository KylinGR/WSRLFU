"""Build an independent v5 overlay plus a raw native JPEG-free PNG/trajectory zip."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import shutil
import zipfile
from itertools import product
from score import read,summary
from public_replay import audited_hash_counts,run
HERE=Path(__file__).resolve().parent
FILES=("native.py","score.py","optical.py","audit_native.py","trace_test.py","trace_test.sha256","public_replay.py",
       "PROTOCOL.md","TRACE_ADDENDUM.md","REPORT.md","PUBLIC.md","acquisition_lock.json","test_lock.json","fit.json",
       "results.json","audit.json","development_diagnostic.py","camera_settings.py","camera_settings.json","independent_decisions.py","independent_decisions.json","figure.py","live_figure.py","live_first.json","build_public.py")
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("/tmp/wsrlfu-alias-v5"))
    parser.add_argument("--assets",type=Path,default=Path("/tmp/wsrlfu-alias-v5-assets"))
    a=parser.parse_args()
    out=a.root/"studies"/HERE.name;out.mkdir(parents=True,exist_ok=True);a.assets.mkdir(parents=True,exist_ok=True)
    for f in FILES:
        shutil.copyfile(HERE/f,out/f)
    shutil.copytree(HERE/"figures",out/"figures",dirs_exist_ok=True)
    fit=read("fit",18,"fixed_optics");test=read("test",60,"fixed_optics")
    hashes={}
    for i in range(60):
        group={}
        for g,c in product(range(2),range(2)):
            p=HERE/"test_fixed_optics"/f"{i:03}_{g}_{c}"/"s_pass"/"episode.json"
            rows={r["kind"]:r for r in json.loads(p.read_bytes())["receipts"]}
            group[f"{g}_{c}"]={k:rows.get(k,{}).get("raw_sha") for k in ("initial","front","side")}
        hashes[str(i)]=group
    compact=out/"public_inputs.json.gz"
    with compact.open("wb") as f:
        with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as sh:
            sh.write(json.dumps(dict(fit=fit,test=test,hashes=hashes),sort_keys=True,separators=(",",":")).encode())
    (out/"public_inputs.sha256").write_text(sha(compact)+"  public_inputs.json.gz\n")
    r=json.loads((HERE/"results.json").read_bytes())["evaluation"]
    pol=json.loads((HERE/"fit.json").read_bytes())["policies"]
    (out/"public_expected.json").write_text(json.dumps(dict(contrasts=r["contrasts"],means=r["means"],counts=r["counts"],policies=pol,optical_hashes=audited_hash_counts(hashes,60)),sort_keys=True,indent=2)+"\n")
    run(out)
    entry=a.root/"reproduce_rgb_alias.py"
    entry.write_text('''"""Recompute the R17 raw-image alias control from compact native branch statistics."""
import runpy
import sys
from pathlib import Path
p=Path(__file__).resolve().parent/"studies"/"rgb_alias_patrol"
sys.path.insert(0,str(p))
runpy.run_path(str(p/"public_replay.py"),run_name="__main__")
''')
    archive=a.assets/"rgb-alias-native-v1.zip"
    q=[]
    for group in ("dev_original","dev_screen","dev_balcony","dev_diagnostic","dev_fixed_optics","fit_fixed_optics","test_fixed_optics","live_first"):
        q.extend(sorted(p for p in (HERE/group).rglob("*") if p.is_file() and p.suffix in (".png",".json",".npz")))
    # Record contents for verification and make the release byte-reproducible.
    with zipfile.ZipFile(archive,"w",allowZip64=True) as z:
        for p in q:
            item=zipfile.ZipInfo(str(p.relative_to(HERE)),date_time=(2026,11,30,0,0,0))
            z.writestr(item,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED if p.suffix==".json" else zipfile.ZIP_STORED,compresslevel=6)
    h=sha(archive)
    (out/"native_asset.json").write_text(json.dumps(dict(filename=archive.name,sha256=h,files=len(q),bytes=archive.stat().st_size,paths_per_world=3),indent=2,sort_keys=True)+"\n")
    whitelist=[*sorted(p for p in out.rglob("*") if p.is_file()),entry]
    (a.root/"SHA256SUMS-RGB-ALIAS").write_text("".join(f"{sha(p)}  {p.relative_to(a.root)}\n" for p in whitelist))
    print(archive,len(q),archive.stat().st_size,h)
if __name__=="__main__":
    main()
