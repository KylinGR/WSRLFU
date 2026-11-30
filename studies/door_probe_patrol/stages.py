from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,sys
from itertools import product
from policy import HERE,PROFILE,MODES,ORDERS,collect,train,evaluate,interval,save
def seal(name,files):
    p=HERE/name;assert not p.exists()
    save(p,dict(utc=datetime.now(timezone.utc).isoformat(),hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}))
def check(name):
    lock=json.loads((HERE/name).read_bytes())
    assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h for f,h in lock['hashes'].items())
stage=sys.argv[1]
if stage=='design':
    assert not (HERE/'fit_native').exists() and not (HERE/'test_native').exists()
    seal('design_lock.json',['PROTOCOL.md','policy.py','stages.py','native.py'])
elif stage=='fit':
    check('design_lock.json');assert not (HERE/'test_native').exists()
    bank=collect('fit');assert len(bank)==96
    plans={}
    for (profile,w),prior,o,m in product(PROFILE.items(),(.5,.875),ORDERS,MODES):
        plans[f'{profile}/{prior}/{o}/{m}']=train(bank,w,prior,o,m)
    save(HERE/'fit_table.json',bank);save(HERE/'plans.json',plans)
    seal('test_lock.json',['design_lock.json','fit_table.json','plans.json'])
elif stage=='test':
    check('test_lock.json');check('design_lock.json')
    bank=collect('test');assert len(bank)==240
    plans=json.loads((HERE/'plans.json').read_bytes());out={};contrast={}
    for profile,p in PROFILE.items():
        for fit_profile in dict.fromkeys(['quiet',profile]):
            for prior,o in product((.5,.875),ORDERS):
                ident=f'{profile}/trained_{fit_profile}/{prior}/{o}';out[ident]={}
                row=out[ident]
                for m in MODES:row[m]=evaluate(bank,plans[f'{fit_profile}/{prior}/{o}/{m}'],p,prior,o)
                contrast[ident]={m:interval(row[m]['losses'],row['adaptive']['losses']) for m in MODES if m!='adaptive'}
    save(HERE/'test_table.json',bank);save(HERE/'results.json',dict(estimates=out,contrasts=contrast))
    print({k:v['one_check'] for k,v in contrast.items() if '0.5/signed' in k})
else:raise ValueError(stage)
