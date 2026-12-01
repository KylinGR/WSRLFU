"""Count shared archive bytes including historical card/library construction."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict

def costs(archive,trace):
    runs=json.loads(gzip.decompress(trace.read_bytes()))["runs"]
    windows={(e["room"],e["old"]) for e in runs.values()}
    with ZipFile(archive) as z:
        size={m.filename:m.compress_size for m in z.infolist()}
    allfiles=set(size);scenes=sorted(k.rsplit("/",1)[0] for k in allfiles if k.endswith("/table.txt"))
    label_sources={}
    for s in scenes:
        sources={s+"/table.txt"}
        for pc in (m for m in allfiles if m.startswith(s+"/planes/") and m.endswith(".pcd")):
            gt=pc[:-4]+"_GT.anno"
            if gt in allfiles:sources.update((gt,pc))
        label_sources[s]=sources
    def nums(members):
        return dict(members=len(members),tables=sum(k.endswith("table.txt") for k in members),
                    pcd=sum(k.endswith(".pcd") for k in members),label_members=sum(k.endswith(".anno") for k in members),
                    compressed_bytes=sum(size[k] for k in members))
    outer=defaultdict(dict);union_train=set()
    domains=sorted({r for r,_ in windows})
    for room in domains:
        gallery=set().union(*(label_sources[s] for s in scenes if s.split("/")[0]!=room))
        priors=set().union(*(label_sources[f"{r}/scene{old}"] for r,old in windows if r==room))
        outer[room]["other_room_library"]=nums(gallery);outer[room]["heldout_old_cards"]=nums(priors)
        union_train|=gallery|priors
        per_arm=defaultdict(set)
        for key,e in runs.items():
            if e["room"]!=room:continue
            q,arm,_,_=key.split("|")
            for d in e["dates"]:
                v=d["visit"];loc=f"{room}/scene{v}";region=per_arm[q+"/"+arm]
                if d["table_bytes"]:region.add(loc+"/table.txt")
                for p in d["opened"]:
                    pc=f"{loc}/planes/{p}/merged_plane_clouds_ds002.pcd"
                    if pc in allfiles:region.add(pc)
        outer[room]["fold_warm_union_including_history"]={k:nums(v|gallery|priors) for k,v in per_arm.items()}
    test_prior=set().union(*(label_sources[f"{r}/scene{v}"] for r,v in windows))
    return dict(receipt_card_sources_for_all_11_historical_scenes=nums(test_prior),
                offline_all_folds_union=nums(union_train),outer_rooms=dict(outer),
                input_compressed_archive_bytes=archive.stat().st_size)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("trace",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(costs(a.archive,a.trace),sort_keys=True,indent=2)+"\n")
