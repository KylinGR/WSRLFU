"""Prospective source and split locks. Simulator-only registers never enter a learner's data."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];SRC=H.parent/'rgb_alias_patrol'
BASE={'logged':1891700001,'full':1891800001,'test':1891900001}
N={'logged':576,'full':96,'test':144}
A=('pass','wait','descend');TAGS=A+tuple('s_'+x for x in A)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def seal(name,files,extra):
    p=H/name;assert not p.exists()
    save(p,dict(utc=datetime.now(timezone.utc).isoformat(),files={str(x.relative_to(ROOT)):sha(x) for x in files},**extra))
def verify(name):
    for k,z in json.loads((H/name).read_bytes())['files'].items():assert sha(ROOT/k)==z,k
def registry():
    reg={}
    for j,split in enumerate(('logged','full','test')):
        rng=np.random.default_rng(1892000001+j);rows=[]
        states=[]
        for block in range(N[split]//12):
            per=[rng.permutation(4) for _ in range(3)]
            states.extend([int(per[k%3][k//3]) for k in range(12)])
        for i in range(N[split]):
            x=states[i];rows.append(dict(index=i,seed=BASE[split]+i,shutter=x//2,cargo=x%2,
                root_draw=float(rng.random()),side_draw=float(rng.random())))
        reg[split]=rows
    return reg
def freeze():
    assert not any((H/n).exists() for n in ('design_lock.json','evaluation_lock.json','raw','policy.json'))
    reg=registry();all_seeds=[x['seed'] for g in reg.values() for x in g];assert len(all_seeds)==len(set(all_seeds))
    previous=set(range(1540100001,1540100005))|set(range(1540200001,1540200019))|set(range(1540300001,1540300061))|set(json.loads((H.parent/'live_contract_choice/registry.json').read_bytes())['seeds'])
    for base,n in [(1511100001,3),(1511200001,36),(1511300001,72),(1511700001,480)]:previous.update(range(base,base+n))
    assert not previous.intersection(all_seeds)
    for split,rows in reg.items():
        if split=='test':continue
        for k in range(3):
            cnt=[sum(i['index']%3==k and (i['shutter'],i['cargo'])==(a//2,a%2) for i in rows) for a in range(4)];assert len(set(cnt))==1
    save(H/'registry.json',reg)
    files=[H/n for n in ('PROTOCOL.md','registry.json','design.py','collect.py','receipt.py')]
    files += [SRC/n for n in ('acquisition_lock.json','native.py','trace_test.py','optical.py')]
    for k in json.loads((H.parent/'window_belief_search/acquisition_lock.json').read_bytes())['files']:files.append(ROOT/k)
    seal('design_lock.json',files,dict(nonoverlap_prior_seeds=len(previous),new_distinct=len(set(all_seeds)),n=N))
if __name__=='__main__':freeze()
