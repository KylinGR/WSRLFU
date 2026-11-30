"""Recover the online count tables and re-solve model actions from released scalar records."""
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
import gzip,json
from domains import native
from planner import LazySource
from query_order import best_worst,next_cell
HERE=Path(__file__).resolve().parent

def policy():
    g,c,_=native();s=LazySource([.125,.875],c,[0.,0.],[90.,90.])
    def get(h,st):
        sub=g[:h+1];start=len(st.cells_read)
        while True:
            w,k=best_worst(sub,*st.interval())
            if w<=1e-9:return sub[-1][k].name,[list(p) for p in st.cells_read[start:]]
            st.request(next_cell(sub,st))
    f,opened=get(2,s)
    return f,opened,{i:get(i,deepcopy(s)) for i in (0,1)}

def main():
    f,first,stages=policy()
    rows=json.loads(gzip.decompress((HERE/'fresh_tables.json.gz').read_bytes()))
    old=json.loads(gzip.decompress((HERE.parent/'live_contract_choice/public_inputs.json.gz').read_bytes()))
    lookup={(v['i'],v['g'],v['c'],v['path']):v for v in old['test']}
    agreement=valid=0
    for i,g,c in product(range(36),range(2),range(2)):
        record=old['live'][f'{i}/{g}/{c}/signed'];state=lookup[i,g,c,record['path']]
        a=stages[state['side']][0]
        agreement+=f==record['root'] and a==record['path']
        valid+=state['ok'] and state['source'] and state['obs']==record['report']==c and record['status']=='supported'
    native_ref=json.loads((HERE/'native_minimal.json').read_bytes())['0.875']
    assert agreement==valid==native_ref['counts']['signed']==144
    p={(r['i'],r['g'],r['c'],r['solver']):r for r in rows}
    counts=Counter();el=0.
    for i,g,c in product(range(24),range(2),range(2)):
        a,b=(p[i,g,c,s] for s in ('deferred','full'))
        for x in (a,b):
            front,side,end=x['logs']
            if x==a:
                assert front['action']==f and front['new_model_cells']==first
                name,lookups=stages[side['symbol']]
                assert 's_'+side['action']==name and side['new_model_cells']==lookups
                counts['sparse_model_calls']+=len(first)+len(lookups)
            else:
                counts['full_model_calls']+=len(front['new_model_cells'])+len(side['new_model_cells'])
            assert x['completed'] and x['core'] and x['eligible'] and x['receipts']['cargo']==end['photo'] and end['returned']==x['answer']==c
        for field in ['front','after','answer','motor_sha','receipts','time']:
            assert a[field]==b[field]
        counts['matched']+=1;counts['signed_rare']+=int(c==0)
        el+=a['time']
    ref=json.loads((HERE/'fresh_results.json').read_bytes());assert counts['matched']==ref['paired']['worlds']
    assert counts['sparse_model_calls']==ref['conditions']['deferred']['total_cells_cold']
    assert counts['full_model_calls']==ref['conditions']['full']['total_cells_cold']
    assert abs(el/96-ref['mean_elapsed']['deferred'])<1e-9
    return {'new_physics':dict(counts),'fresh_mean_seconds':el/96,'old_36_layouts_matched':agreement,'old_signed_valid':valid}
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
