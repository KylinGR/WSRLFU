"""Author-side extraction of small simulated tables for offline numerical reproduction."""
from pathlib import Path
from itertools import product
import gzip,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
rows=[]
for i,g,c,name in product(range(24),range(2),range(2),['deferred','full']):
    d=HERE/'fresh_raw'/f'{i:03}_{g}_{c}'/name
    z=json.loads((d/'episode.json').read_bytes());by={r['kind']:r for r in z['receipts']}
    initial=by.get('initial');end=by.get('cargo')
    ok=bool(z['completed'] and z['core']==0 and initial and initial['turned'] and initial['source_pixels'][2]>=20 and abs(initial['rail']-1.68)<.1)
    licensed=bool(end and end['turned'] and end['source_pixels'][c]>=20 and abs(end['rail'])<.1)
    with np.load(d/'motion.npz') as trace:
        mot=hashlib.sha256(b''.join(trace[k].tobytes() for k in ['trace','carriage'])).hexdigest()
    rows.append(dict(i=i,g=g,c=c,solver=name,front=z['first'],after=z['continuation'],answer=z['declared'],core=ok,
                     eligible=licensed,time=z['time']-z['decision'],logs=z['online_model_calls'],completed=z['completed'],motor_sha=mot,
                     receipts={k:r['raw_sha'] for k,r in by.items() if r['turned']}))
p=HERE/'fresh_tables.json.gz'
p.write_bytes(gzip.compress((json.dumps(rows,sort_keys=True,separators=(',',':'))+'\n').encode(),mtime=0))
