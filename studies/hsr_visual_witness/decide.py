"""Calibrate using other rooms and seal actual test signatures before evaluation."""
import argparse
from pathlib import Path
from rank import load,save
from verification import Evaluator

def fit(records,goal):
    if len(records)<10:return None
    rows=sorted(records,key=lambda x:x[0]);correct=0;cut=None
    for i,(value,ok) in enumerate(rows):
        correct+=int(ok);n=i+1
        if n<len(rows) and rows[n][0]==value:continue
        if n>=10 and correct/n>=goal:cut=float(value)
    return cut

def run_outer(outer,ranking,evaluation,candidates,out):
    files=sorted((ranking/outer).glob("calibration_*.json"))
    allowed={f.stem.removeprefix("calibration_") for f in files}
    assert outer not in allowed and len(allowed)==4
    lab=Evaluator(evaluation,candidates,allowed)
    ref={"nearest":[],"fused":[]}
    for f in files:
        for row in load(f):
            assert row["room"]==f.stem.removeprefix("calibration_")
            for key in ref:
                picked=row["rank"][key]
                if picked is not None:
                    result=lab.state(row,picked[0])[0]
                    ref[key].append((picked[2],result=="correct"))
    cut={k:{str(goal):fit(scores,goal) for goal in (.8,.9)} for k,scores in ref.items()}
    signed=[]
    for row in load(ranking/outer/"heldout.json"):
        assert row["room"]==outer
        info={k:v for k,v in row.items() if k!="rank"}
        decisions={k:v[0] if v is not None else None for k,v in row["rank"].items()}
        decisions["always_defer"]=None
        for k,goals in cut.items():
            pick=row["rank"][k]
            for goal,threshold in goals.items():
                decisions[k+"_"+goal]=(pick[0] if pick is not None and threshold is not None and pick[2]<=threshold else None)
        info["decisions"]=decisions;signed.append(info)
    assert {r for r,_ in lab.opened}==allowed
    out.mkdir(parents=True,exist_ok=True)
    return save(out/(outer+".json"),dict(outer=outer,cutoffs=cut,
        accessed_calibration_scenes=sorted([list(a) for a in lab.opened]),signed=signed))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("ranking",type=Path);ap.add_argument("evaluation",type=Path)
    ap.add_argument("candidates",type=Path);ap.add_argument("out",type=Path);ap.add_argument("--outer");a=ap.parse_args()
    rooms=sorted(v.name for v in a.ranking.iterdir() if v.is_dir())
    hashes={r:run_outer(r,a.ranking,a.evaluation,a.candidates,a.out) for r in [a.outer] if r} if a.outer else {
            r:run_outer(r,a.ranking,a.evaluation,a.candidates,a.out) for r in rooms}
    save(a.out/("sha256_"+(a.outer or "all")+".json"),hashes)
