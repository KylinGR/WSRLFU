"""Acquire three exact map odometry members from the pinned public field dataset."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from urllib.error import URLError
from time import sleep

IDS = ("2024-11-18-13-48-19", "2024-11-18-17-31-36", "2024-12-09-11-28-28")
REV = "af6b6dd6f91696f8ec8c98134e195514834911b2"
ROOT = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/"
def fetch_all(catalog, out):
    src=json.loads(catalog.read_text())
    assert src["sha"]==REV
    files={x["rfilename"]:x for x in src["siblings"]}
    out.mkdir(parents=True,exist_ok=True)
    def one(m):
        name=m+"/data/dlio_map_odometry.tar"
        entry=files[name];dest=out/(m+".tar");expected=entry["lfs"]["sha256"]
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:return
        for attempt in range(4):
            try:
                req=Request(ROOT+REV+"/"+name+f"?download=true&probe={attempt}",headers={"Accept-Encoding":"identity"})
                with urlopen(req,timeout=35) as r: data=r.read(entry["size"]+1)
                if len(data)!=entry["size"] or hashlib.sha256(data).hexdigest()!=expected:
                    raise IOError("Archive size or digest mismatch")
                dest.write_bytes(data);print(m,len(data),expected,flush=True);return
            except (IOError,URLError):
                if attempt==3:raise
                sleep(1+attempt)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(one,IDS))
if __name__=="__main__":fetch_all(Path(sys.argv[1]),Path(sys.argv[2]))
