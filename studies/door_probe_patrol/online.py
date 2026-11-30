"""Feed a frozen controller only observations acquired during its live native integration."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import numpy as np
import native
import importlib.util
policy_spec = importlib.util.spec_from_file_location("two_preview_policy",Path(__file__).with_name("policy.py"))
policy = importlib.util.module_from_spec(policy_spec)
policy_spec.loader.exec_module(policy)
HERE,key,mask,save=policy.HERE,policy.key,policy.mask,policy.save

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def decide(plan,history):
    front=history[0][1];state=(front,);previous=()
    for act,value in history[1:]:
        state+=(act,mask(plan['mode'],previous,act,value));previous+=(act,)
    return state

def step(plan,history):
    return plan['action'].get(key(decide(plan,history)),'pass')

def boot():
    global sim,plans
    sim=native.ProbeWindow()
    plans={k.split('/')[-1]:v for k,v in json.loads((HERE/'plans.json').read_bytes()).items() if k.startswith('mixed/0.5/signed/')}

def execute(params):
    i,g,c,d,mode=params;directory=HERE/'online_native'/f'{i:03d}_{g}_{c}_{d}'/mode
    directory.mkdir(parents=True,exist_ok=True); file=directory/'episode.json'
    if file.exists():return
    plan=plans[mode];record=sim.execute(native.config('test',i,g,c,d),partial(step,plan),directory)
    last=record['decisions'][-1];state=decide(plan,last['observations'])
    y=plan['action'].get(key(state+(last['action'],record['obs'])),-1)
    record['declaration']=y;record['controller']=mode
    np.savez_compressed(directory/'motion.npz',track=np.asarray(sim.track,np.float32),carriage=np.asarray(sim.cart_log,np.float32))
    temp=file.with_suffix('.tmp');temp.write_text(json.dumps(record,separators=(',',':'))+'\n');temp.replace(file)

def audit():
    estimates=json.loads((HERE/'results.json').read_bytes())['estimates']['mixed/trained_mixed/0.5/signed']
    rows=[];differences=[];counts={m:Counter() for m in ('adaptive','one_check')}
    for file in sorted((HERE/'online_native').glob('*/*/episode.json')):
        r=json.loads(file.read_bytes());world=file.parents[1].name;mode=r['controller']
        seq=[s['action'] for s in r['decisions']];route='_'.join(seq)
        base=HERE/'test_native'/world/route;ref=json.loads((base/'episode.json').read_bytes())
        same_native=all(r[k]==ref[k] for k in ('decisions','obs','ok','source','time','beam','reason','receipts','actions'))
        same_rgb={f.name:digest(f) for f in file.parent.glob('*.png')}=={f.name:digest(f) for f in base.glob('*.png')}
        with np.load(file.parent/'motion.npz') as a,np.load(base/'motion.npz') as b:
            same_motion=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
        y=r['declaration'];status=('failure' if not r['ok'] else 'unknown' if y<0 else 'wrong' if y!=r['config']['cargo'] else 'supported' if r['source'] and r['obs']==y else 'correct_without_source')
        counts[mode][status]+=1
        if not all((same_native,same_motion,same_rgb)):differences.append([world,mode,same_native,same_rgb,same_motion])
        rows.append([world,mode,route,status,r['time']])
    assert len(rows)==480
    comp={m:dict(counts[m])==estimates[m]['counts'] for m in counts}
    out=dict(jobs=240,integrations=len(rows),native_differences=differences,signed_counts=counts,agreement_with_heldout_branch_scoring=comp,records=rows)
    save(HERE/'online_results.json',out);print(len(rows),len(differences),comp,counts)
    assert not differences and all(comp.values())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('seal','run','audit'));p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    if a.stage=='seal':
        assert not (HERE/'results.json').exists() and not (HERE/'online_lock.json').exists()
        save(HERE/'online_lock.json',dict(hashes={n:digest(HERE/n) for n in ('test_lock.json','ONLINE.md','online.py')}))
    else:
        native.verify(HERE/'online_lock.json');native.verify(HERE/'test_lock.json')
        if a.stage=='run':
            jobs=product(range(30),(0,1),(0,1),(0,1),('adaptive','one_check'))
            with ProcessPoolExecutor(a.workers,initializer=boot) as pool:list(pool.map(execute,jobs))
        else:audit()
