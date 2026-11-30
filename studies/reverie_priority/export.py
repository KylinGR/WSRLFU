"""Anonymous sufficient statistics for the registered elevation-band analysis."""
import argparse
import json
from pathlib import Path
import numpy as np
from run import P, VARIANTS, records


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args()
    cohorts=json.loads((P/"freeze.json").read_text())["cohorts"]
    output={}
    for split,ids in cohorts.items():
        for mode in VARIANTS:
            groups=records(a.root,ids,mode)
            output[split+"_"+mode+"_plateau_count"]=np.array([len(h["plateaus"]) for h in groups],np.uint8)
            rows=[]
            for i,h in enumerate(groups):
                for case in h["cases"]:
                    bits=case["schedules"]["up_lowest"]["early"]["bits"]
                    rows.append([i,case["common"],case["origin_terminal_geodesic"],*case["elevations"],
                                 *[-1 if v is None else v for v in bits]])
            output[split+"_"+mode+"_rows"]=np.array(rows,dtype=float).reshape(-1,9)
    np.savez_compressed(P/"anonymous_inputs.npz",**output)


if __name__=="__main__":main()
