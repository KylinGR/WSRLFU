"""Build an incremental v5 overlay. Only the new direct native branches are bundled here."""
from pathlib import Path
import json,sys, gzip,zipfile,shutil,argparse,hashlib
HERE=Path(__file__).resolve().parent
FILES=("PROTOCOL.md","PUBLIC.md","REPORT.md","decision.py","stages.py","collect.py","audit.py","public_replay.py","build_public.py","acquisition_lock.json","assessment_lock.json","plans.json","fit_records.json","calibration.json","results.json","audit.json")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):h.update(block)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path("/tmp/wsrlfu-alias-option-v5"));ap.add_argument("--assets",type=Path,default=Path("/tmp/wsrlfu-alias-option-v5-assets"));a=ap.parse_args()
    out=a.root/"studies"/HERE.name;out.mkdir(parents=True,exist_ok=True);a.assets.mkdir(exist_ok=True,parents=True)
    for f in FILES:shutil.copyfile(HERE/f,out/f)
    packed={k:json.loads((HERE/(k+"_records.json")).read_bytes()) for k in ("fit","test")}
    source=out/"branch_statistics.json.gz"
    with source.open("wb") as f:
        with gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as z:z.write(json.dumps(packed,sort_keys=True,separators=(",",":")).encode())
    (out/"public_expected.json").write_text(json.dumps({"input_sha256":sha(source)},indent=2)+"\n")
    entry=a.root/"reproduce_rgb_alias_option.py"
    entry.write_text('''"""Recompute voluntary purchase against equally fitted blind and direct policies."""
from pathlib import Path
import runpy,sys
folder=Path(__file__).resolve().parent/"studies"/"rgb_alias_option"
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/"public_replay.py"),run_name="__main__")
''')
    archive=a.assets/"rgb-alias-direct-native-v1.zip"
    parents=("fit_direct","test_direct")
    files=sorted(p for folder in parents for p in (HERE/folder).rglob("*") if p.is_file() and p.suffix in (".json",".npz",".png"))
    with zipfile.ZipFile(archive,"w") as z:
        for p in files:
            m=zipfile.ZipInfo(str(p.relative_to(HERE)),date_time=(2026,11,30,0,0,0))
            z.writestr(m,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED if p.suffix==".json" else zipfile.ZIP_STORED,compresslevel=6)
    artifact=dict(files=len(files),size=archive.stat().st_size,sha256=sha(archive),filename=archive.name)
    (out/"native_asset.json").write_text(json.dumps(artifact,sort_keys=True,indent=2)+"\n")
    inventory=sorted([entry,*[p for p in out.rglob("*") if p.is_file()]])
    (a.root/"SHA256SUMS-RGB-ALIAS-OPTION").write_text("".join(f"{sha(p)}  {p.relative_to(a.root)}\n" for p in inventory))
    print(json.dumps(artifact))
if __name__=="__main__":main()
