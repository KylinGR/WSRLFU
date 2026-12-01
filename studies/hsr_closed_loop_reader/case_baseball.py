"""Regenerate the illustrative miswrite example after signatures and ablations were sealed."""
import argparse,json
from pathlib import Path
from score import Scorer,load_gzip

def extract(trace,visual):
    b=load_gzip(trace);judge=Scorer(visual);room="BigRoom";name="055_baseball"
    cases={"usual":b["runs"]["0.8|scope|BigRoom|4"]}
    for q in b["interventions"]:
        if (q["room"],q["old"],q["name"])==(room,4,name):cases["skip_write_on_visit_"+str(4+q["lag"])]=q["episode"]
    assert len(cases)==3
    out={}
    for k,episode in cases.items():
        values=[]
        for v in episode["dates"]:
            row=v["rows"][name];picked=row["pick"];seen,labels,ids,_=judge.scene(room,v["visit"])
            values.append(dict(visit=v["visit"],requested=row["asked"],shared_opened=v["opened"],how=row["how"],
                 memory_source=row["source"],wrote=row["wrote"],requested_name_in_scene=name in seen,
                 signed_support=None if picked is None else picked["plane"],status=judge.adjudicate(room,v["visit"],name,row)[0],
                 strict_named_match=[] if picked is None else sorted(labels[ids[picked["plane"]][picked["local"]]])))
        out[k]=values
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("trace",type=Path);p.add_argument("visual",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(extract(a.trace,a.visual),indent=2,sort_keys=True)+"\n")
