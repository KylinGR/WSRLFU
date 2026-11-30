from pathlib import Path
import argparse,hashlib,gzip,shutil,zipfile,json
HERE=Path(__file__).resolve().parent
FILES=("PROTOCOL.md","PUBLIC.md","REPORT.md","planner.py","collect.py","analyze.py","raw_audit.py","independent.py","replay.py","build_public.py","registry.json","design_lock.json","plans.json","results.json","native_audit.json","raw_audit.json","independent.json","collected.json")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for data in iter(lambda:f.read(1<<20),b""):h.update(data)
 return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
 p=argparse.ArgumentParser();p.add_argument("--stage",type=Path,default=Path("/tmp/wsrlfu-live-contract-v5"));p.add_argument("--assets",type=Path,default=Path("/tmp/wsrlfu-live-contract-v5-assets"));a=p.parse_args()
 out=a.stage/"studies"/HERE.name;out.mkdir(parents=True,exist_ok=True);a.assets.mkdir(parents=True,exist_ok=True)
 for f in FILES:shutil.copyfile(HERE/f,out/f)
 pack=dict(fit=read(HERE.parent/"rgb_alias_option"/"fit_records.json"),test=read(HERE/"test_records.json"),live=read(HERE/"live_records.json"))
 compact=out/"public_inputs.json.gz"
 with compact.open("wb") as f:
  with gzip.GzipFile(fileobj=f,filename="",mode="wb",mtime=0) as z:z.write(json.dumps(pack,separators=(",",":"),sort_keys=True).encode())
 (out/"public_inputs.sha256").write_text(sha(compact)+"  public_inputs.json.gz\n")
 entry=a.stage/"reproduce_live_contract.py"
 entry.write_text('''"""Reproduce the matched online forecast and receipt dispatches."""
import runpy,sys
from pathlib import Path
folder=Path(__file__).resolve().parent/"studies"/"live_contract_choice"
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/"replay.py"),run_name="__main__")
''')
 archive=a.assets/"live-contract-choice-native-v1.zip"
 paths=sorted(k for k in (HERE/"raw").rglob("*") if k.is_file() and k.suffix in (".png",".npz",".json"))
 with zipfile.ZipFile(archive,"w") as z:
  for item in paths:
   k=zipfile.ZipInfo(str(item.relative_to(HERE)),date_time=(2026,11,30,0,0,0))
   z.writestr(k,item.read_bytes(),compress_type=zipfile.ZIP_DEFLATED if item.suffix==".json" else zipfile.ZIP_STORED,compresslevel=6)
 details=dict(sha256=sha(archive),bytes=archive.stat().st_size,files=len(paths),name=archive.name)
 (out/"native_asset.json").write_text(json.dumps(details,indent=2,sort_keys=True)+"\n")
 inventory=sorted([entry,*[p for p in out.rglob("*") if p.is_file()]])
 (a.stage/"SHA256SUMS-LIVE-CONTRACT").write_text("".join(f"{sha(x)}  {x.relative_to(a.stage)}\n" for x in inventory))
 print(json.dumps(details,sort_keys=True))
if __name__=="__main__":main()
