"""Read only acquired history from each live two-preview trajectory, with post hoc source audit."""
from pathlib import Path
import json,hashlib
from collections import Counter
from itertools import product
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;MAIN=HERE.parent/'door_probe_patrol'
def main():
    assert (MAIN/'results.json').exists()
    fit=json.loads((HERE/'fit.json').read_bytes())
    out={}
    for prior in ('0.5','0.875'):
        policy=fit['priors'][prior]['policy'];cnt=Counter()
        for i,g,c,l in product(range(30),range(2),range(2),range(2)):
            d=MAIN/'online_native'/f'{i:03}_{g}_{c}_{l}'/'adaptive'
            z=json.loads((d/'episode.json').read_bytes());queries=[]
            for k in z['decisions']:
                (first,front),*rest=k['observations'];assert first=='front'
                h='/'.join(str(x) for x in [front,*[v for pair in rest for v in pair]])
                p=policy[h];assert p['action']==k['action']
                queries.extend(p['new']);cnt['acquired_history_actions']+=1
            assert len(queries)==len(set(map(tuple,queries)))
            cnt['jobs']+=1;cnt['rows']+=len(queries);cnt['rare_models_unopened']+=int(all(k[1]!=0 for k in queries))
            a=z['declaration'];assert (a==z['obs'] if z['obs']>=0 else a==-1)
            if a>=0:
                rec=next(r for r in z['receipts'] if r['kind']=='cargo')
                sha=hashlib.sha256(np.array(Image.open(d/'cargo.png').convert('RGB')).tobytes()).hexdigest()
                assert rec['turned'] and sha==rec['raw_sha'] and rec['source_pixels'][c]>=20 and abs(rec['rail'])<.1 and a==c and z['ok']
                cnt['signed']+=1;cnt['signed_class_'+str(c)]+=1
            else:
                cnt['unknown']+=1;cnt['unknown_class_'+str(c)]+=1
        out[prior]=dict(cnt)
    (HERE/'online_audit.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out)
if __name__=='__main__':main()
