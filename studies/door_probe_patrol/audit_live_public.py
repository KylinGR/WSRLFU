"""Inspect every live policy acquisition in the published native record bundles using CPU only."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    report=json.loads((ROOT/'online_results.json').read_bytes())
    records=[]
    for file in sorted((ROOT/'online_native').glob('*/*/episode.json')):
        z=json.loads(file.read_bytes());world=file.parents[1].name;mode=file.parent.name
        plan=json.loads((ROOT/'plans.json').read_bytes())[f'mixed/0.5/signed/{mode}']['action']
        actions=[]
        for step in z['decisions']:
            history=step['observations'];keys=[history[0][1]]
            for nm,cue in history[1:]:keys.extend([nm,cue])
            assert plan['/'.join(map(str,keys))]==step['action']
            actions.append(step['action'])
        label=plan.get('/'.join(map(str,keys+[actions[-1],z['obs']])),-1)
        assert label==z['declaration']
        route='_'.join(actions);ref=ROOT/'test_native'/world/route
        branch=json.loads((ref/'episode.json').read_bytes())
        for name in ['decisions','obs','ok','source','time','beam','reason','receipts','actions']:assert branch[name]==z[name]
        with np.load(ref/'motion.npz') as a,np.load(file.parent/'motion.npz') as b:
            assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
        assert {x.name:sha(x) for x in ref.glob('*.png')}=={x.name:sha(x) for x in file.parent.glob('*.png')}
        status='failure' if not z['ok'] else 'unknown' if label<0 else 'wrong' if label!=z['config']['cargo'] else 'supported' if z['source'] and z['obs']==label else 'correct_without_source'
        records.append([world,mode,route,status,z['time']])
    assert records==report['records'] and len(records)==480
    print(len(records),'online controller traces independently matched every published action and physical branch.')
if __name__=='__main__':main()
