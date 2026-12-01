"""Recompute every curved Go2 fit and test result from the published native outcomes."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    dest=parser.parse_args().out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    if dest==HERE or any(dest.glob("*.json")):
        parser.error("use a new results directory")
    for command in (["study.py","fit"],["study.py","test"],["verify.py"],["profile_controller.py"],["repeated_rate.py"]):
        subprocess.run([sys.executable, str(HERE/command[0]),*command[1:],"--out",str(dest)],
                       check=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
    check={}
    for filename,metrics in (("fit.json",["high","permission_value","cost_of_box_design"]),
                             ("results.json",["hindsight_excess","hindsight_difference","fitted_reference_panel_max"])):
        source=json.loads((HERE/filename).read_bytes())["clocks"]
        got=json.loads((dest/filename).read_bytes())["clocks"]
        values=[abs(row[measure]-got[c]["domains"][d][p][measure])
                for c,sc in source.items() for d,dc in sc["domains"].items()
                for p,row in dc.items() for measure in metrics]
        check[filename]={"entries":len(values),"max_discrepancy":max(values)}
        assert max(values)<1e-6, (filename,max(values))
    (dest/"reproduction.json").write_text(json.dumps(check,indent=2,sort_keys=True)+"\n")
    print(check)


if __name__=="__main__":
    main()
