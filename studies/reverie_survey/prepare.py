"""Extract necessary study metadata from the public authors' pinned source zip."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

PIN="d136a307a72b48f66c20382e7b2755c7d012f6c6"
URL=f"https://codeload.github.com/YuankaiQi/REVERIE/zip/{PIN}"
EXPECTED="ae248eb40d284f22fc90c008440750bf2bc883aaad2979a8da75789580d1973a"


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--zip",type=Path,required=True)
    args=p.parse_args()
    if not args.zip.exists():
        with urlopen(URL,timeout=120) as src,args.zip.open("wb") as dst:
            while buf:=src.read(1<<20):dst.write(buf)
    assert hashlib.sha256(args.zip.read_bytes()).hexdigest()==EXPECTED
    with ZipFile(args.zip) as archive:
        for item in archive.namelist():
            prefix=f"REVERIE-{PIN}/"
            if not item.startswith(prefix) or item.endswith("/"):continue
            name=item[len(prefix):]
            if (name.startswith("connectivity/") and name.endswith("_connectivity.json")) or name.startswith("tasks/REVERIE/data/BBox/") or name in ("tasks/REVERIE/data/REVERIE_train.json","tasks/REVERIE/data/REVERIE_val_unseen.json"):
                target=args.root/name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read(item))


if __name__=="__main__":
    main()
