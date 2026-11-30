from pathlib import Path
from datetime import datetime,timezone
from itertools import product
import json, hashlib,sys,argparse
from decision import DIRECT,SIDE,MODES,rules,evaluate
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/"rgb_alias_patrol"
sys.path.insert(0,str(OLD))
from optical import side_visibility
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
def seal(name,paths,**extra):
    target=HERE/name;assert not target.exists()
    save(target,dict(files={str(p.relative_to(ROOT)):sha(p) for p in paths},utc=datetime.now(timezone.utc).isoformat(),**extra))
def check(name):
    for k,v in json.loads((HERE/name).read_bytes())["files"].items():assert sha(ROOT/k)==v,k
def freeze():
    assert not (HERE/"fit_direct").exists() and not (HERE/"test_direct").exists()
    seen={}
    for split,n in (("fit",18),("test",60)):
        raw=OLD/(split+"_fixed_optics")
        inventory=sorted(raw.glob("*/*/episode.json"));assert len(inventory)==12*n
        assert {p.parent.name for p in inventory}==set(SIDE)
        seen[split]=dict(previous_branches=len(inventory),previous_names=list(SIDE),present_direct=0)
    files=[HERE/f for f in ("PROTOCOL.md","collect.py","decision.py","stages.py")]
    files += [OLD/f for f in ("acquisition_lock.json","test_lock.json","native.py","trace_test.py","optical.py","results.json","fit.json")]
    seal("acquisition_lock.json",files,old_inventories=seen)
def extract(split,n):
    out=[]
    for i,g,c,path in product(range(n),(0,1),(0,1),DIRECT+SIDE):
        base=OLD/(split+"_fixed_optics") if path in SIDE else HERE/(split+"_direct")
        z=json.loads((base/f"{i:03}_{g}_{c}"/path/"episode.json").read_bytes())
        assert z["executor"]==path and z["config"]["lead"]==31 and z["config"]["design"]=="fixed_optics"
        r={k["kind"]:k for k in z["receipts"]};First=r["initial"];t=r.get("cargo")
        ok=z["completed"] and z["core"]==0 and First["turned"] and First["source_pixels"][2]>=20 and abs(First["rail"]-1.68)<.1
        source=t and t["turned"] and t["source_pixels"][c]>=20 and abs(t["rail"])<.10
        out.append(dict(i=i,g=g,c=c,path=path,front=int(side_visibility(r.get("front"))),side=int(side_visibility(r.get("side"))),
                        obs=z["declared"] if t else -1,source=bool(source),ok=bool(ok),time=z["time"]-z["decision"]))
    return out
def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("freeze","fit","test"));a=parser.parse_args()
    if a.stage=="freeze":freeze();return
    check("acquisition_lock.json")
    if a.stage=="fit":
        assert not (HERE/"test_direct").exists()
        rows=extract("fit",18);pol={m:rules(rows,m) for m in MODES}
        save(HERE/"plans.json",pol);save(HERE/"fit_records.json",rows);save(HERE/"calibration.json",evaluate(rows,pol,18))
        seal("assessment_lock.json",[HERE/f for f in ("acquisition_lock.json","plans.json","fit_records.json","calibration.json")])
    else:
        check("assessment_lock.json")
        rows=extract("test",60);policy=json.loads((HERE/"plans.json").read_bytes())
        save(HERE/"test_records.json",rows);save(HERE/"results.json",evaluate(rows,policy,60))
if __name__=="__main__":main()
