"""Normal-form enumeration of 81 local controllers and a separate per-pair perfect-reader bound."""
from pathlib import Path
import json
from itertools import product
from collections import defaultdict, Counter
import argparse
import numpy as np

ROUTES=("s_pass","s_wait","s_descend")
READS=(-1,0,1)
HERE=Path(__file__).resolve().parent


def load(folder,n):
    examples=[]
    for i,g,c in product(range(n),(0,1),(0,1)):
        routes={}
        for path in ROUTES:
            z=json.loads((folder/f"{i:03}_{g}_{c}"/path/"episode.json").read_bytes())
            records={q["kind"]:q for q in z["receipts"]}
            s=records.get("side")
            if s is None or not s["turned"]:
                side=-1
            else:
                _,_,n_mark,span,blue=s["f"]
                side=int(blue>=15 if n_mark==1 else n_mark>=2 and span>=7 and blue>=max(7,.022*span**2))
            assert path=="s_pass" or side==prev
            prev=side
            initial=records["initial"];terminal=records.get("cargo")
            core=z["core"]==0 and initial["turned"] and initial["source_pixels"][2]>=20 and abs(initial["rail"]-1.68)<.1
            ok=bool(z["completed"] and core)
            result=-1 if terminal is None else int(z["declared"])
            exposed=bool(terminal and terminal["turned"] and terminal["source_pixels"][c]>=20 and abs(terminal["rail"])<.1)
            elapsed=z["time"]-z["decision"]
            vals=[elapsed+(90. if a==-1 or not ok else 0. if a==c==result and exposed else 180.) for a in READS]
            routes[path]=(result,vals,elapsed+(0. if ok and exposed else 90.))
        examples.append((i,g,c,side,routes))
    return examples


def options(examples):
    rules=[]
    for path in ROUTES:
        for labels in product(READS,repeat=3):
            score=sum(row[-1][path][1][labels[row[-1][path][0]+1]+1] for row in examples)
            rules.append((score,path,labels))
    return min(rules,key=lambda r:r[0])[1:]


def evaluate(train,test):
    policies={"masked":{0:options(train)},"sighted":{s:options([row for row in train if row[3]==s]) for s in READS}}
    n=len(test)//4
    totals={k:np.zeros(n) for k in (*policies,"relaxed_blind")}
    choices={k:Counter() for k in policies}
    for i,g,c,s,z in test:
        for k in policies:
            path,labels=policies[k][s if k=="sighted" else 0]
            obs,vals,_=z[path]
            totals[k][i]+=vals[labels[obs+1]+1]/4.
            choices[k][f"shutter{g}:{path}"]+=1
    for i,c in product(range(n),(0,1)):
        reports=[z for j,g,t,s,z in test if i==j and t==c]
        totals["relaxed_blind"][i]+=min(sum(z[path][2] for z in reports) for path in ROUTES)/4.
    return dict(means={k:float(a.mean()) for k,a in totals.items()},route_counts={k:dict(v) for k,v in choices.items()},per_layout={k:a.tolist() for k,a in totals.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path,nargs="?",default=HERE);args=parser.parse_args()
    result=evaluate(load(args.root/"fit_fixed_optics",18),load(args.root/"test_fixed_optics",60))
    original=json.loads((HERE/"results.json").read_bytes())["evaluation"]
    for k,j in (("sighted","sighted"),("masked","blind"),("relaxed_blind","optimal_blind_oracle")):
        assert np.allclose(result["per_layout"][k],original["per_layout"][j],rtol=0,atol=1e-8)
    print(json.dumps(result,sort_keys=True,indent=2))
