"""Evaluate the registered failure of unconditional pooling under cargo-dependent traffic."""
from pathlib import Path
from collections import defaultdict
import json
HERE=Path(__file__).resolve().parent
def main():
    fit=json.loads((HERE.parent/'door_probe_patrol/fit_table.json').read_bytes())
    out={}
    for p in (.5,.875):
        result={}
        for profile,conditional in [('mixed',(.5,.5)),('class_dependent',(.25,.75))]:
            masses=defaultdict(lambda:[0.,0.])
            for tree in fit:
                row=tree['probe_pass'];c=row['c'];d=conditional[c]
                masses[row['probe']][c]+=(p if c else 1-p)*(d if row['late'] else 1-d)
            result[profile]={s:w[1]/sum(w) for s,w in masses.items()}
        out[str(p)]=result
    (HERE/'coupled_boundary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
