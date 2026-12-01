"""Audit 72 independently executed simulator runs from the portable PNG/NPZ records."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def verify():
    allrows=json.loads((P/'live_results.json').read_bytes())
    expected={(r['world'],r['method']):r for r in allrows['rows']}
    n=images_ok=motion=repeat=0;groups={}
    for file in sorted((P/'native/live').glob('*/*/episode.json')):
        world,policy=file.parents[1].name,file.parent.name;ref=expected[world,policy]
        r=json.loads(file.read_bytes());p=file.parent;c=r['world'][2];old=r['world'][3];current=r['world'][4]
        with np.load(p/'motion.npz') as a:
            assert sha(a['track'])==r['track'] and sha(a['rail'])==r['carriage'];motion+=1
        reads=[e for e in r['events'] if e['a'].startswith('read')]
        assert all(e['value']==old[int(e['a'][-1])] for e in reads)
        assert len({e['a'] for e in reads})==len(reads)
        receipt=r['live'];signed=receipt['label'] if receipt else -1
        correct=False
        if receipt:
            raw=np.asarray(Image.open(p/'transmitted.png').convert('RGB'))
            assert sha(raw)==receipt['photo']
            q=next(q for q in r['receipt'] if q['cargo']==c and q['open']==current[r['source']])
            assert q['sha']==receipt['photo'] and q['y']==receipt['y']
            images_ok+=1;correct=signed>=0 and c==signed and q['eligible'] and r['served']
        status='correct' if correct else 'omitted' if signed<0 or not r['served'] else 'wrong'
        assert status==ref['status']
        paid=r['elapsed']+8*len(reads)+{'correct':0,'omitted':90,'wrong':180}[status]
        assert abs(paid-ref['cost'])<1e-8
        sig=(world,tuple(e['a'] for e in r['events']))
        physical=(r['track'],r['carriage'],r['elapsed'],receipt['photo'] if receipt else None,status)
        if sig in groups:assert physical==groups[sig];repeat+=1
        groups[sig]=physical;n+=1
    assert len(expected)==n==72 and repeat==24
    return dict(native_integrations=n,motor_and_rail_file_checks=motion,transmitted_png_receipts=images_ok,identical_independent_reruns=repeat)
if __name__=='__main__':
    detail=verify();(P/'trace_checks.json').write_text(json.dumps(detail,indent=2)+'\n')
