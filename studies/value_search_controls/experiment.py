"""Calibration-only tuning and fixed-test comparison of published search rules."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from collections import Counter
from itertools import product
import argparse
import json
import multiprocessing
import numpy as np
from search import Search, ROOT, DIRECT, NULL, roots, exact, price

HERE=Path(__file__).resolve().parent
P=.875
CONTRACTS=('forecast','signed')
BUDGET=(32,128,512,4096)
MODES=('rho','voi_explicit','voi_collapsed')
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def seed(*items):return int.from_bytes(sha256(str(items).encode()).digest()[:8],'big')
def checksum(p):return sha256(p.read_bytes()).hexdigest()
def fit_bank():return read(HERE.parent/'window_belief_search'/'fit_records.json')
def fold(tree):return (tree['pass']['i']//3)%3
def make_policy(bank,algo,c,kap,budget,k,ctr):
    t0=perf_counter()
    nodes=roots(bank,P,ctr)
    prep=perf_counter()-t0
    metrics=Counter()
    pol={}
    for h,n in nodes.items():
        for key,point in [(h,n)]+[(h+('side',o),v) for (a,o),v in n.children.items() if a=='side' and o!=NULL]:
            t=perf_counter()
            if algo=='exact':
                a,_=exact(point)
            else:
                solver=Search(algo,c,kap,seed('study-search-20261130',k,ctr,key))
                a=solver.plan(point,budget)
                metrics['transition_samples']+=solver.calls
                metrics['analytic_terminal_calls']+=solver.risk_queries
                metrics['expanded_nodes']+=len(solver.tree)
            metrics['action_seconds']+=perf_counter()-t;metrics['decisions']+=1
            pol[key]=a
            for (act,obs),next_node in point.children.items():
                if act!=a or a=='side' or obs==NULL:continue
                pol[key+(a,obs)]=next_node.best
    return pol,{**dict(metrics),'model_seconds':prep}
def evaluate(bank,pol,contract):
    sums=Counter(); statuses=Counter(); roots_used=Counter()
    for z in bank:
        r=z['pass'];h=(r['lead'],r['front']);root=pol.get(h,'pass');a=root
        if a=='side':
            h=h+('side',z['s_pass']['side']);a=pol.get(h,'pass')
        row=z[('s_' if root=='side' else '')+a];label=pol.get(h+(a,row['obs']),-1)
        p=P if r['t'] else 1-P;penalty=price(row,label,contract)
        sums['mass']+=p;sums['loss']+=p*(row['time']+penalty);sums['elapsed']+=p*row['time']
        status=('failure' if not row['ok'] else 'unknown' if label<0 else 'wrong' if label!=r['t'] else 'correct_unsupported' if not(row['source'] and row['obs']==label) else 'supported')
        statuses[status]+=1;roots_used[root]+=1
    return {'loss':sums['loss']/sums['mass'],'elapsed':sums['elapsed']/sums['mass'],'counts':dict(statuses),'roots':dict(roots_used)}
def tune_one(par):
    mode,c,kap=par;bank=fit_bank()
    vals=[]
    for f,ctr,run in product(range(3),CONTRACTS,range(3)):
        tr=[z for z in bank if fold(z)!=f];va=[z for z in bank if fold(z)==f]
        pol,_=make_policy(tr,mode,c,kap,512,10000+run,ctr)
        vals.append(evaluate(va,pol,ctr)['loss'])
    return {'mode':mode,'c':c,'kappa':kap,'cv_mean':float(np.mean(vals)),'scores':vals}
def test_one(par):
    mode,c,kap,budget,run,ctr=par
    pol,d=make_policy(G_TRAIN,mode,c,kap,budget,run,ctr)
    return {**evaluate(G_TEST,pol,ctr),**d,'mode':mode,'c':c,'kappa':kap,'budget':budget,'run':run,'contract':ctr}
def main():
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['tune','test']);pa.add_argument('--workers',type=int,default=10);args=pa.parse_args()
    check=[HERE/x for x in ('PROTOCOL.md','experiment.py','search.py')]
    if args.stage=='tune':
        assert not (HERE/'lock.json').exists()
        grid=[(m,c,k) for m in MODES for c in (10,90,300) for k in ((0.,) if m=='rho' else (0.,.02,.05))]
        with ProcessPoolExecutor(args.workers) as pool: results=list(pool.map(tune_one,grid))
        chosen={m:min([v for v in results if v['mode']==m],key=lambda x:x['cv_mean']) for m in MODES}
        write(HERE/'tuning.json',results)
        write(HERE/'lock.json',{'sha256':{p.name:checksum(p) for p in check+[HERE/'tuning.json']},'best':{m:[x['c'],x['kappa']] for m,x in chosen.items()},'fit_sha256':checksum(HERE.parent/'window_belief_search'/'fit_records.json')})
        print({k:(v['c'],v['kappa'],v['cv_mean']) for k,v in chosen.items()},flush=True);return
    global G_TRAIN,G_TEST
    lock=read(HERE/'lock.json')
    assert all(checksum(HERE/name)==v for name,v in lock['sha256'].items())
    G_TRAIN=fit_bank();G_TEST=read(HERE.parent/'window_image_confirmation'/'records.json')
    assert len(G_TEST)==1920
    exact_test={ctr:test_one(('exact',0.,0.,0,0,ctr)) for ctr in CONTRACTS}
    targets=read(HERE.parent/'window_image_confirmation'/'results.json')['estimates']['0.875']
    result_tasks=[(m,*lock['best'][m],b,i,ctr) for m,b,i,ctr in product(MODES,BUDGET,range(8),CONTRACTS)]
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool: rows=list(pool.map(test_one,result_tasks))
    summary={}
    for mode,b,ctr in product(MODES,BUDGET,CONTRACTS):
        group=[v for v in rows if (v['mode'],v['budget'],v['contract'])==(mode,b,ctr)]
        means={k:float(np.mean([v.get(k,0) for v in group])) for k in ('loss','elapsed','action_seconds','decisions','transition_samples','analytic_terminal_calls','expanded_nodes')}
        means.update(min_loss=min(v['loss'] for v in group),max_loss=max(v['loss'] for v in group))
        summary.setdefault(mode,{}).setdefault(str(b),{})[ctr]=means
    write(HERE/'results.json',{'exact':exact_test,'summary':summary,'complete_runs':rows,'source_reference':targets['exact_signed'],'test_records_sha256':checksum(HERE.parent/'window_image_confirmation'/'records.json')})
    print('reference',targets['exact_signed'], 'exact fitted',exact_test['signed'],flush=True)
    print({m:[round(summary[m][str(b)]['signed']['loss'],2) for b in BUDGET] for m in MODES},flush=True)
if __name__=='__main__':main()
