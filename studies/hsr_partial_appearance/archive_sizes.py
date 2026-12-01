"""Compare separate-record transfers with bulk, exact, same-window appearance archives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zlib
import numpy as np
from quantized import Reader
from run import population, instance, NativeBroker

class Sizer(Reader):
    def __init__(self, gallery, bits):
        super().__init__(gallery,bits,"reopen")
        self.headers={}

    def header(self,key,card):
        row=super().header(key,card)
        self.headers[key]=row["payload"]+np.asarray(row["radius"],dtype="<f8").tobytes()
        return row

def bulk(chunks):
    payload=b"".join(chunks)
    return 0 if not payload else 1+min(len(payload),len(zlib.compress(payload,6)))

def run(args):
    broker=NativeBroker(args.work,args.geometry)
    details={}
    for room,old,cards,route,classic,cuts in population(args.visual,args.work):
        for cutoff in ("0.8","0.9"):
            for bits in (1,2,4,8):
                reader=Sizer(classic.gallery,bits)
                initial=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                episode=instance(room,old,initial,route,broker.day,reader,cuts[cutoff],"scope")
                vec=lambda keys:[np.asarray(reader.full_archive[k],dtype="<f8").tobytes() for k in sorted(keys)]
                sizes=dict(full_bulk_read=bulk(vec(reader.seen)),full_bulk_store=bulk(vec(reader.registered)),
                           coarse_bulk_read=bulk([reader.headers[k] for k in sorted(reader.seen)])+bulk(vec(reader.fetched)),
                           coarse_bulk_store=bulk([reader.headers[k] for k in sorted(reader.registered)])+bulk(vec(reader.registered)),
                           coarse_discrete_read=reader.costs()["actual_wire_bytes"],full_discrete_read=reader.costs()["eager_wire_matched_history"],
                           pcd_payload=sum(d["pcd_bytes"] for d in episode["dates"]))
                details[f"{cutoff}/{bits}/{room}/{old}"]=sizes
    totals={}
    for k,v in details.items():totals.setdefault("/".join(k.split("/")[:2]),Counter()).update(v)
    args.out.write_text(json.dumps(dict(arms=totals,windows=details),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","visual","geometry","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
