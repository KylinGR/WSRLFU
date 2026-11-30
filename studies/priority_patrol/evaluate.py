"""Prospective scoring, with matched physics and layout-level simultaneous uncertainty."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np
from contracts import ORDERS, physical_answer, reply, needs_origin, observations

HERE=Path(__file__).resolve().parent
Q=.25
PENALTY=120.
DIRECTIONS=('up','down')

def outcome(row,issued,order,truth):
    value=reply(row['receipts'],order) if issued else None
    task_error=issued and value!=truth
    return np.array([row['seconds']+PENALTY*(not row['service'] or task_error),row['seconds'],
        sum(e['event'].startswith('transport_') for e in row['events']),not row['service'],
        issued and value is None,issued and value is not None and value!=truth,
        sum(bit==-1 for bit in observations(row['receipts'])),row['branch']=='return'],dtype=float)

def compare(doc,direction,order):
    rows=doc['rows']
    early,passed,returned=[rows[direction+'_'+tag] for tag in ('early','pass','return')]
    reached=next(e for e in passed['events'] if e['event']=='dispatch')['ok']
    selected=returned if reached and needs_origin(passed['receipts'],order) else passed
    world=doc['config']['world']
    truth=physical_answer(world,order)
    return np.array([[outcome(row,issued,order,truth) for issued,row in enumerate(pair)]
                     for pair in ((early,early),(passed,selected))])

def simultaneous_ci(values,worlds):
    # Stratified mean over all 64 exact worlds. The independent jitter units
    # contain both routes, queries, order events and every physical branch.
    centered=np.empty_like(values)
    for w in range(64):
        mask=worlds==w
        n=mask.sum()
        assert n==5
        centered[mask]=(values[mask]-values[mask].mean(axis=0))*np.sqrt(n/(n-1))
    se=np.sqrt((centered**2).sum(axis=0))/len(worlds)
    rng=np.random.default_rng(1273600001)
    draws=[]
    for _ in range(50):
        weights=rng.choice([-1.,1.],size=(400,len(values)))
        error=weights@centered/len(worlds)
        draws.extend(np.max(np.abs(error)/np.maximum(1e-12,se),axis=1))
    t=float(np.quantile(draws,.95))
    mean=values.mean(axis=0)
    return t,np.column_stack([mean-t*se,mean+t*se]).tolist()

def main():
    from collect import check
    check()
    docs=[json.loads(p.read_bytes()) for p in sorted((HERE/'test_raw').glob('layout_*.json'))]
    assert len(docs)==320
    worlds=np.array([d['config']['world'] for d in docs])
    orders=list(ORDERS.values())
    grid=np.array([[[compare(d,direction,order) for order in orders] for direction in DIRECTIONS] for d in docs])
    # layout, direction, order, first action, issuance, metric
    weighted=(1-Q)*grid[:,:,:,:,0,:]+Q*grid[:,:,:,:,1,:]
    delta=weighted[:,:,:,0,:]-weighted[:,:,:,1,:]
    crit,bands=simultaneous_ci(delta[:,:,:,0].reshape(len(docs),4),worlds)
    output=dict(n=len(docs),q=Q,penalty=PENALTY,critical=crit,metrics=['mission_seconds','elapsed_seconds',
        'lift_rides','failed_service','unknown_issued','wrong_issued','unknown_raw_fields','origin_return'],cells={})
    regress=[]
    for j,direction in enumerate(DIRECTIONS):
        for k,order in enumerate(ORDERS):
            key=direction+'_'+order
            output['cells'][key]=dict(early=weighted[:,j,k,0].mean(axis=0).tolist(),
                pass_then_resolve=weighted[:,j,k,1].mean(axis=0).tolist(),
                delta=delta[:,j,k].mean(axis=0).tolist(),simultaneous95=bands[2*j+k],
                conditional_return_given_order=float(grid[:,j,k,1,1,7].mean()))
        action=np.array([0,1]) if j==0 else np.array([1,0])
        semantic=np.stack([weighted[:,j,k,a,0] for k,a in enumerate(action)],axis=1)
        shared=weighted[:,j,:,:,0].mean(axis=1)
        per_layout=shared.min(axis=1)-semantic.mean(axis=1)
        output.setdefault('query_blind',{})[direction]=dict(best_shared_first_action=['early','pass'][shared.mean(axis=0).argmin()],
            best_shared_minus_semantic=float(shared.mean(axis=0).min()-semantic.mean()),
            clairvoyant_shared_minus_semantic=float(per_layout.mean()))
        regress.append(semantic.mean(axis=1))
    output['sensitivity']={}
    for q in (0,.05,.1,.25,.5,.75,1):
        value=(1-q)*grid[:,:,:,:,0,0]+q*grid[:,:,:,:,1,0]
        output['sensitivity'][str(q)]=(value[:,:,:,0]-value[:,:,:,1]).mean(axis=0).tolist()
    output['rank']={}
    for direction in DIRECTIONS:
        origin=1 if direction=='up' else 3
        for order in permutations((1,2,3)):
            s=np.array([compare(d,direction,order) for d in docs]);v=(1-Q)*s[:,:,0,0]+Q*s[:,:,1,0]
            output['rank'][direction+'_'+''.join(map(str,order))]=dict(rank=order.index(origin)+1,
                delta=float((v[:,0]-v[:,1]).mean()),conditional_return_given_order=float(s[:,1,1,7].mean()))
    output['all_paths']=sum(len(d['rows']) for d in docs)
    output['completed']=sum(r['service'] for d in docs for r in d['rows'].values())
    output['failures']=[(d['config']['i'],key,row['reason']) for d in docs for key,row in d['rows'].items() if not row['service']]
    (HERE/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
