"""Rebuild the registered sample from supplied public identities and recorded entropy without redrawing."""
import argparse,csv,json,random
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).resolve().parent
def sha(path):return sha256(path.read_bytes()).hexdigest()
def rebuild(metadata,old,training):
    locked=json.loads((HERE/"lock.json").read_text())
    assert sha(HERE/"registry.json")==locked["registry_sha256"]
    current=json.loads((HERE/"registry.json").read_text())
    previous=json.loads(old.read_text());base=json.loads(training.read_text())
    assert sha(metadata)==base["metadata_sha256"]
    seen={r["visit_id"] for r in previous["calibration"]+previous["test"]}
    used={r["visit_id"] for r in base["training"]}
    assert len(seen)==757 and not seen&used
    buckets=defaultdict(list)
    with metadata.open() as f:
        for row in csv.DictReader(f):
            if row["fold"]=="Training" and row["visit_id"] in seen:
                buckets[row["visit_id"]].append(row)
    eligible=[sorted(catalog,key=lambda x:int(x["video_id"]))[2] for catalog in buckets.values() if len(catalog)>=3]
    eligible.sort(key=lambda x:int(x["visit_id"]))
    random.Random(int(current["entropy"])).shuffle(eligible)
    assert eligible[:483]==current["calibration"] and eligible[483:]==current["test"]
    return {"catalog":len(eligible),"calibration":483,"evaluation":242,"earlier_eligible":len(seen),
            "distinct_video_ids":len({r["video_id"] for r in eligible}),
            "distinct_visit_ids":len({r["visit_id"] for r in eligible}),
            "overlap_with_700_training_visits":len({r["visit_id"] for r in eligible}&used),
            "metadata_sha256":sha(metadata),"registry_sha256":sha(HERE/"registry.json"),
            "order_adjunct_heldout_videos_open_at_protocol_lock":json.loads((HERE.parent/"order_compiler/protocol_lock.json").read_text())["test_videos_open"],
            "note":"Reconstructed using recorded entropy; timestamps and prior non-access are contemporaneous records, not provable from final file bytes alone."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--metadata",required=True,type=Path)
    p.add_argument("--old",required=True,type=Path);p.add_argument("--training",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    with a.output.open("x") as f:json.dump(rebuild(a.metadata,a.old,a.training),f,indent=2,sort_keys=True);f.write("\n")
