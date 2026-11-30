"""Secondary full-grid comparison for elicitation using robust root regrets."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json,os,time
import numpy as np
from planner import LazySource,exact
from domains import native,topology,source_models,weights
from query_order import next_cell,best_worst
HERE=Path(__file__).resolve().parent
def case(args):
    depth,k,shape,price,queue,kind=args
    _,_,records=native()
    graph=topology(depth,price,queue,records);cells=source_models(k,price,kind);w=weights(k,shape)
    st=LazySource(w,cells,[0.]*3,[price]*3)
    t=time.perf_counter()
    while True:
        reg,idx=best_worst(graph,*st.interval())
        if reg<=1.e-8:break
        st.request(next_cell(graph,st))
    seconds=time.perf_counter()-t
    pol,v,qs=exact(graph,cells@w)
    assert qs[idx]-v < 1.e-7
    return {'p':args,'reads':len(st.cells_read),'same_tie_choice':pol[-1]==idx,'regret':float(qs[idx]-v),
            'seconds':seconds,'root':graph[-1][idx].name}
def main():
    inputs=list(product((2,3),(2,16,64),('uniform','head'),(50,90),(False,True),('constant','coupled')))
    with ProcessPoolExecutor(max_workers=8) as pool:
        out=list(pool.map(case,inputs))
    original=json.loads((HERE/'results.json').read_bytes())
    assert len(out)==len(original['composed'])==96
    report={'cells':sum(a['reads'] for a in out),'agreements':sum(a['same_tie_choice'] for a in out),
            'max_regret':max(a['regret'] for a in out),'median_seconds':float(np.median([a['seconds'] for a in out]))}
    for mode in ('paired','recourse','absolute','absolute_matched_order'):
        d=[a['reads']-b['solvers'][mode]['reads'] for a,b in zip(out,original['composed'])]
        report['versus_'+mode]={'fewer':sum(x<0 for x in d),'same':sum(x==0 for x in d),'more':sum(x>0 for x in d)}
    (HERE/'grid_query.json').write_text(json.dumps({'all':out,'summary':report},indent=2,sort_keys=True)+'\n')
    print(report)
if __name__=='__main__':main()
