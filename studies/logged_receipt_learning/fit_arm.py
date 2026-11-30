"""Run inside a scratch directory containing a single arm's projected observational records, no simulator or registry."""
import json,sys
from pathlib import Path
from learning import train
H=Path(__file__).resolve().parent
rows=json.loads((H/'observations.json').read_bytes());arm=sys.argv[1];assert len(rows)==576
g={}
for n in (48,144,576):
    for method in (('dp','direct','blind','snips','pouct','rule','always_pass','always_descend') if arm=='logged' and n==576 else ('dp',)):
        g[f'{arm}_{n}_{method}']=train(rows[:n],method)
(H/'models.json').write_text(json.dumps(g,sort_keys=True,indent=2)+'\n')
