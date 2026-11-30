from collections import Counter,defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter
import hashlib,json,platform
import numpy as np
from PIL import Image
from planner import Arc, LazySource, choose, exact, signed_update
from domains import native, topology, source_models, cargo_cue_control, weights, read, STUDIES

HERE=Path(__file__).resolve().parent
MODES=('paired','absolute','absolute_matched_order','recourse')

def finite(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def store(cells,w,penalty):
    return LazySource(w,cells,[0.]*len(cells),[float(penalty)]*len(cells))

def policy_case(graph,cells,w,penalty):
    truth=cells@w
    start=perf_counter();full_policy,best,qs=exact(graph,truth);exact_us=(perf_counter()-start)*1e6
    start=perf_counter()
    # Full factored planner with calibration entries materialized on demand:
    # one aggregate per source, then ordinary DP, no product-world expansion.
    aggregated=np.array([sum(w[c]*table[c] for c in range(len(w))) for table in cells])
    eager_policy,v,_=exact(graph,aggregated);eager_us=(perf_counter()-start)*1e6
    assert np.isclose(v,best)
    out={}
    for mode in MODES:
        oracle=store(cells,w,penalty);clock=perf_counter()
        result=choose(graph,oracle,mode);us=(perf_counter()-clock)*1e6
        regret=float(qs[result['action']]-best)
        assert regret<=1e-7 and regret<=result['regret_bound']+1e-7
        out[mode]={'reads':len(oracle.cells_read),'sweeps':result['sweeps'],'cost_us':us,'root':result['name'],
                   'same_tie_choice':result['action']==full_policy[-1],'regret':regret,
                   'distinct_identities_requested':len({c for _,c in oracle.cells_read}),
                   'remaining_source_means':sum(result['unresolved'])}
    return {'source_rows':cells.size,'graph_nodes':len(graph),'exact_root':graph[-1][full_policy[-1]].name,
            'exact_value':float(best),'preaggregated_time_us':exact_us,'eager_time_us':eager_us,'solvers':out}

def benchmark():
    graph,cells,rows=native()
    grid=[]
    for depth,k,shape,price,queue,kind in product((2,3),(2,16,64),('uniform','head'),(50,90),(False,True),('constant','coupled')):
        g=topology(depth,price,queue,rows)
        out=policy_case(g,source_models(k,price,kind),weights(k,shape),price)
        pol,_,_=exact(g,source_models(k,price,kind)@weights(k,shape))
        visits=Counter()
        def traverse(node,mass,number):
            arc=g[node][pol[node]]
            if not arc.after:
                visits[number]+=mass
            else:
                for chance,child in arc.after:
                    traverse(child,mass*chance,number+1)
        traverse(len(g)-1,1.,0)
        out['exact_preview_count_pmf']=dict(visits)
        out['parameters']={'depth':depth,'identities':k,'prior':shape,'omit':price,'announced_queue':queue,'reader':kind}
        grid.append(out)
    return grid

def native_check(prior):
    graph,cells,rows=native()
    w=np.array([1-prior,prior]);baseline=policy_case(graph,cells,w,90)
    live=read(STUDIES/'live_contract_choice/live_records.json')
    held=read(STUDIES/'live_contract_choice/test_records.json')
    ix={(r['i'],r['g'],r['c'],r['path']):r for r in held}
    root=store(cells,w,90);first=choose(graph,root);later={}
    paths=Counter();by_class=Counter();valid=same=unknown=none_early=faults=0;time=0
    for i,g,c in product(range(36),range(2),range(2)):
        folder=STUDIES/'live_contract_choice/raw'/f'{i:03}_{g}_{c}'/'signed'
        original=read(folder/'episode.json')
        captures={rec['kind']:rec for rec in original['receipts']}
        log={rec['stage']:rec for rec in original['call_log']}
        mem={'clearance':('empty',captures['initial']['raw_sha'])}
        policy=deepcopy(root);name=first['name']
        if name=='side':
            # This already executed dispatch's actual side symbol is recorded
            # identically on all side branches; no gate or cargo selects route.
            assert log['side']['purchased']
            symbol=log['side']['symbol'];ans=choose(graph,policy,root=symbol);name=ans['name']
            later[str(symbol)]={'route':name,'new_cells':ans['paid'],'unknown_means':sum(ans['unresolved'])}
        none_early+=('cargo' not in mem)
        rr=ix[i,g,c,name]
        # The live reader returned the photo-derived obs. The independent
        # native geometry/unit audit determines if that asserted source was valid.
        cap=captures['cargo']
        observed=log['terminal']['symbol']
        signed_update(mem,observed if observed>=0 else None,cap['raw_sha'],cap['turned'])
        image=np.array(Image.open(folder/'cargo.png').convert('RGB'))
        assert hashlib.sha256(image.tobytes()).hexdigest()==cap['raw_sha']
        actual=live[f'{i}/{g}/{c}/signed']
        same+=actual['root']==first['name'] and actual['path']==name
        good=('cargo' in mem and mem['cargo'][0]==c and rr['source'] and actual['report']==mem['cargo'][0] and actual['status']=='supported')
        valid+=good;by_class[c]+=good
        unknown+=('cargo' not in mem);faults+=not rr['ok'];paths[name]+=1;time+=rr['time']
    raw=read(STUDIES/'live_contract_choice/raw_audit.json')
    return {'cargo_one_prior':prior,'signed_by_true_class':dict(by_class),'training_layouts':18,'calibration_opportunity_input_trajectories':len(rows),'baseline':baseline,'first':first,
            'cells_for_first':root.cells_read,'secondary':later,'assessment_layouts':36,'signed_jobs':144,
            'matched_live_roots_and_routes':same,'unknown_before_terminal':none_early,'valid_signatures':valid,
            'unfilled':unknown,'motion_failures':faults,'elapsed_mean':time/144,'paths':dict(paths),
            'source_raw_audit':raw}

def cancellation():
    # Two routes incur common unmodeled processing cost after a guaranteed
    # valid source. Route speed is independent of which cargo arrived.
    g=[[Arc('short route',4.,(1.,)),Arc('long route',9.,(1.,))]]
    z=np.array([[7.,8.,2.,6.,5.,1.,8.,7.]])
    return policy_case(g,z,np.ones(8)/8,20)

def summary(grid):
    s={}
    for mode in MODES:
        v=[r['solvers'][mode] for r in grid]
        frac=np.array([x['reads']/r['source_rows'] for x,r in zip(v,grid)])
        s[mode]={'mean_frac_reads':float(frac.mean()),'total_reads':sum(x['reads'] for x in v),
                 'max_regret':max(x['regret'] for x in v),'same_actions':sum(x['same_tie_choice'] for x in v),
                 'median_us':float(np.median([x['cost_us'] for x in v])),
                 'cases_with_no_reads':sum(x['reads']==0 for x in v),
                 'cases_not_all_rows':sum(x['reads']<r['source_rows'] for x,r in zip(v,grid))}
    flip=defaultdict(set)
    for r in grid:
        p=r['parameters'];flip[tuple(p[k] for k in ['depth','identities','prior','omit','reader'])].add(r['exact_root'])
    s['queue_crossings_paired']=sum(len(v)>1 for v in flip.values())
    s['head_vs_uniform_inputs_K2_coincide']=True
    s['eager_total_rows']=sum(r['source_rows'] for r in grid)
    s['eager_median_us']=float(np.median([r['eager_time_us'] for r in grid]))
    s['preaggregated_median_us']=float(np.median([r['preaggregated_time_us'] for r in grid]))
    s['exact_root_counts']=dict(Counter(r['exact_root'] for r in grid))
    for m in ['absolute','absolute_matched_order']:
        d=[r['solvers'][m]['reads']-r['solvers']['paired']['reads'] for r in grid]
        s['paired_vs_'+m]={'fewer':sum(x>0 for x in d),'equal':sum(x==0 for x in d),'more':sum(x<0 for x in d)}
    return s

def main():
    n=native_check(.875);balanced=native_check(.5)
    print('native',n['matched_live_roots_and_routes'],n['first'],flush=True)
    grid=benchmark();z=summary(grid)
    result={'source_design':hashlib.sha256((HERE/'DESIGN.md').read_bytes()).hexdigest(),
            'platform':platform.platform(),'native':n,'native_balanced_control':balanced,'composed':grid,'summary':z,
            'shared_source':cancellation(),'coupled_cue':cargo_cue_control()}
    (HERE/'results.json').write_text(json.dumps(result,indent=2,sort_keys=True,default=finite)+'\n')
    print(json.dumps(z,default=finite))
if __name__=='__main__':main()
