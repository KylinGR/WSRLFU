"""Author-side export of the native public scalar tables and acquired-history logs."""
import json,gzip
from pathlib import Path
from itertools import product
D=Path(__file__).resolve().parent;M=D.parent/'door_probe_patrol'
bundle={}
rows=[]
for i,g,c,l in product(range(30),range(2),range(2),range(2)):
    e=json.loads((M/'online_native'/f'{i:03}_{g}_{c}_{l}'/'adaptive/episode.json').read_bytes())
    cap=next((v for v in e['receipts'] if v['kind']=='cargo' and v['turned']),None)
    rows.append({'c':c,'g':g,'late':l,'layout':i,'decisions':e['decisions'],'declaration':e['declaration'],'obs':e['obs'],
        'source_valid':bool(e['ok'] and cap and abs(cap['rail'])<.10 and cap['source_pixels'][c]>=20),
        'terminal_sha':cap['raw_sha'] if cap else None})
bundle['online']=rows
(D/'public_numbers.json.gz').write_bytes(gzip.compress(json.dumps(bundle,sort_keys=True,separators=(',',':')).encode(),mtime=0))
