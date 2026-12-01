"""Independent checks of primary policy costs, clocks, and uncertainty contracts."""
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
from evaluate import Branches,SequenceGame,CORNERS,POINTS,HERE,STUDIES,INDEX,dump


def direct_primary(data,method):
    # These two complete dispatch rules are specified in the original study's report.
    # Fresh probabilities enter only after deciding which archive source and station to use.
    totals=np.zeros((12,5))
    for i,g,h in data.worlds:
        lo,up=h
        cue=data.branches[i,g,True,0,0,'pass']['side']
        if method=='joint':
            need_side=not lo
            route='descend' if lo else 'wait' if cue else 'pass'
            delay,count=0,1
        elif method=='legacy':
            need_side=bool(up)
            if up and cue: route,delay,count='wait',0,1
            else:route,delay,count='descend' if lo else 'pass',12 if up else 0,2
        else:raise ValueError(method)
        row=data.branches[i,g,need_side,0,delay,route]
        elapsed=row['elapsed']; totals[i,0]+=elapsed/8;totals[i,1]+=count/8
        photos={(q['open'],q['cargo']):q for q in row['receipt']}
        for s1,s2,c in product((0,1),repeat=3):
            shutters=(s1,s2)
            mass=(.85 if s1==lo else .15)*(.85 if s2==up else .15)/16
            q=photos.get((shutters[max(0,row['source'])],c))
            if row['source']<0 or q is None or not row['served'] or q['y']<0:
                totals[i,3]+=mass
            elif q['y']==c and q['eligible']:totals[i,2]+=mass
            else:totals[i,4]+=mass
    costs=totals[:,0]+8*totals[:,1]+90*totals[:,3]+180*totals[:,4]
    return totals,costs


def main():
    data=Branches('test')
    target=json.load(open(STUDIES/'priced_archive_patrol/results.json'))['primary']
    primary={}
    for m in ('joint','legacy'):
        metrics,loss=direct_primary(data,m)
        saved=target[m]['layout']
        for i,q in enumerate(saved):
            assert max(abs(metrics[i]-[q[x] for x in ('time','reads','correct','omitted','wrong')]))<1e-7
            assert abs(loss[i]-q['loss'])<1e-7
        primary[m]={'mean_cost':loss.mean(),'mean_seconds_after_dispatch':metrics[:,0].mean(),
                    'mean_historical_reads':metrics[:,1].mean(),'correct':metrics[:,2].mean(),
                    'omitted':metrics[:,3].mean(),'wrong':metrics[:,4].mean()}
    for m in ('one_step','one_total','legacy_clock'):
        assert all(target[m]['layout'][i]==target['joint']['layout'][i] for i in range(12))
    delay={}
    for sec in (0,12):
        passed=0
        for i,g,c in product(range(12),range(2),range(2)):
            r=data.branches[i,g,True,0,sec,'descend']
            image=next(x for x in r['receipt'] if x['cargo']==c and x['open'])
            passed+=int(r['served'] and image['eligible'] and image['y']==c)
        delay[sec]=passed
    assert delay=={0:48,12:0}

    z=json.load(open(HERE/'frozen_realizations.json'))['late12/8']
    reported=json.load(open(STUDIES/'implementable_regret'/'frozen_policies.json'))['late12/8']
    game=SequenceGame(data,'late12',8)
    def decode(v):return np.array([v.get('/'.join(col),0.) for col in game.columns])
    best_det=decode(z['best_deterministic'])
    mixed=sum(s['p']*game.vector_for_table(reported['policies'][s['id']]['actions']) for s in reported['games']['*']['support'])
    refs=[game.vector_for_table(reported['policies'][reported['anchors'][str(theta)]]['actions']) for theta in CORNERS]
    store=[]
    for x in (best_det,mixed):
        store.append(np.array([game.layout_stats[:,j,INDEX['loss']]@(x-refs[j]) for j in range(4)]))
    dd,mm=store
    # Post-hoc descriptive comparison of maxima. Resample physical layouts with replacement
    # within each prespecified floor-height group, retaining every intervention in a layout.
    rng=np.random.default_rng(850231)
    batches=np.hstack([rng.choice(np.arange(h,12,3),size=(20000,4),replace=True) for h in (0,1,2)])
    delta=dd[:,batches].mean(axis=-1).max(axis=0)-mm[:,batches].mean(axis=-1).max(axis=0)
    out={'heldout_primary':primary,'joint_equals_strong_controls_on_all_12_layouts':True,'delay_valid_frames':delay,
         'deterministic_minus_mixed_excess_at_four_corners':(dd-mm).mean(axis=1).tolist(),
         'largest_corner_excess_difference':dd.mean(axis=1).max()-mm.mean(axis=1).max(),
         'descriptive_95pc_stratified_12_layout_interval_for_difference_of_maxima':np.quantile(delta,[.025,.975]).tolist(),
         'note':'Current shutters are shared designed interventions. These intervals condition on the fitting layouts, specified drift and protocol.'}
    dump(HERE/'verification.json',out)
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
