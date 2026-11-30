"""Recompute decisions from ray endpoints and ordered floor alert status without the scorer."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

HERE=Path(__file__).resolve().parent
ORDERS={'lowest':(1,2,3),'highest':(3,2,1)}
DIRECTIONS=('up','down')
P=.25
F=120

def demand_answer(status,order):
    # Unknown earlier floor can outrank every subsequent known alarm.
    for floor in order:
        if status[floor-1] is None:
            return None
        if status[floor-1]:
            return floor
    return 0

def station_alarm(bits):
    return True if 1 in bits else False if bits==(0,0) else None

def decode(row,word,stats):
    by_floor={}
    for pair in row['receipts']:
        ids=[]
        for frame in pair['frames']:
            bits=[]
            for ch,ray in enumerate(frame['receipts']):
                if not frame['turned'] or not ray['gauge_coverage'] or ray['distance']<0:
                    bit=-1
                else:
                    endpoint=abs(ray['origin'][1]+ray['distance']*ray['direction'][1])
                    bit=1 if abs(endpoint-1.48)<.025 else 0 if abs(endpoint-1.90)<.025 else -1
                assert bit==ray['bit']
                if bit in (0,1):
                    stats['verified_ray_channels']+=1
                    stats['wrong_ray_channels']+=bit!=((word>>(2*(pair['floor']-1)+ch))&1)
                bits.append(bit)
            if not bits:bits=[-1,-1]
            assert bits==frame['bits']
            ids.append(bits)
        assert len(ids)==2
        accepted=tuple(a if a==b else -1 for a,b in zip(*ids))
        assert list(accepted)==pair['bits']
        by_floor[pair['floor']]=station_alarm(accepted)
    return tuple(by_floor.get(i) for i in (1,2,3))

def query_price(row,status,objective,truth,ordered):
    ans=demand_answer(status,objective)
    return row['seconds']+F*int(not row['service'] or (ordered and ans!=truth))

def audit(root):
    paths=sorted(root.glob('layout_*.json'))
    all_cost=[]
    stats=Counter()
    total_need=Counter()
    truths=Counter()
    words=[]
    for f in paths:
        episode=json.loads(f.read_text());rows=episode['rows'];word=episode['config']['world']
        words.append(word)
        status={key:decode(row,word,stats) for key,row in rows.items()}
        stats['motor_branches']+=len(rows)
        stats['failed_branches']+=sum(not r['service'] for r in rows.values())
        floor_truth=tuple(bool((word>>(2*i))&3) for i in range(3))
        for name,o in ORDERS.items():
            truth=demand_answer(floor_truth,o)
            truths[name,truth]+=1
        cost=np.empty((2,2,2,2))
        for dr,direction in enumerate(DIRECTIONS):
            prefix=direction+'_'
            initial=rows[prefix+'pass']
            revisit=rows[prefix+'return']
            ix0=next(i for i,e in enumerate(initial['events']) if e['event']=='dispatch')
            ix1=next(i for i,e in enumerate(revisit['events']) if e['event']=='dispatch')
            assert initial['events'][:ix0+1]==revisit['events'][:ix1+1]
            assert initial['receipts']==revisit['receipts'][:len(initial['receipts'])]
            stats['identical_dispatch_prefixes']+=1
            dispatched=bool(initial['events'][ix0]['ok'])
            stats['successful_dispatch_'+direction]+=int(dispatched)
            for qi,(name,o) in enumerate(ORDERS.items()):
                follows=dispatched and demand_answer(status[prefix+'pass'],o) is None
                total_need[direction,name]+=follows
                truth=demand_answer(floor_truth,o)
                for ordered in (0,1):
                    choose='return' if ordered and follows else 'pass'
                    for j,tag in enumerate((choose,'early')):
                        k=prefix+tag
                        cost[dr,qi,j,ordered]=query_price(rows[k],status[k],o,truth,ordered)
        all_cost.append(cost)
    z=np.array(all_cost)
    if root.name=='test_raw':
        assert len(z)==320 and set(Counter(words).values())=={5}
    q0=z[:,:,:,1,0]-z[:,:,:,0,0]
    q1=z[:,:,:,1,1]-z[:,:,:,0,1]
    diff=(1-P)*q0+P*q1
    # Conditional stochasticity is over terrain draws in each designed world.
    margins=diff.mean(0)
    se=None
    groups=[np.flatnonzero(np.array(words)==i) for i in sorted(set(words))]
    simultaneous=None
    interaction=None
    if min(map(len,groups))>1:
        se=(sum(diff[g].var(0,ddof=1)/len(g) for g in groups)**.5/len(groups)).tolist()
        resid=np.zeros((len(z),4))
        for g in groups:
            resid[g]=(diff[g]-diff[g].mean(0)).reshape(len(g),4)/np.sqrt(1-1/len(g))
        scaled=resid/np.linalg.norm(resid,axis=0)
        rng=np.random.default_rng(1273600001)
        bootstrap=[]
        for _ in range(100):
            signs=2*rng.integers(0,2,(200,len(z)))-1
            bootstrap.extend(np.max(abs(signs@scaled),axis=1))
        crit=np.quantile(bootstrap,.95)
        lo=margins-crit*np.array(se)
        hi=margins+crit*np.array(se)
        simultaneous={'critical':float(crit),'bounds_lo':lo.tolist(),'bounds_hi':hi.tolist()}
        # Secondary paired contrast formulated after the four original margins were known.
        # The two work orders share exactly the same early paths and empty-order paths.
        up=diff[:,0,0]-diff[:,0,1]
        down=diff[:,1,0]-diff[:,1,1]
        contrasts=np.stack((up,down,up-down),axis=1)
        gres=np.zeros_like(contrasts)
        for g in groups:
            gres[g]=(contrasts[g]-contrasts[g].mean(0))/np.sqrt(1-1/len(g))
        norm=np.linalg.norm(gres,axis=0)
        sd=norm/len(z)
        rng=np.random.default_rng(1273600019)
        maxima=[]
        for _ in range(100):
            signs=2*rng.integers(0,2,(200,len(z)))-1
            maxima.extend(np.max(abs(signs@(gres/norm)),axis=1))
        bound=float(np.quantile(maxima,.95))
        mu=contrasts.mean(0)
        interaction={'labels':['up lowest-highest','down lowest-highest','up contrast minus down contrast'],
                     'mean':mu.tolist(),'critical':bound,
                     'simultaneous95':np.stack((mu-bound*sd,mu+bound*sd),axis=1).tolist(),
                     'status':'Post hoc paired signed contrast; its success cannot satisfy the prospective four-sign test.'}
    # Best rule allowed one shared initial action per route versus the work-order specific minimum.
    priced=z.mean(0)@np.array([1-P,P])
    shared=priced.mean(1).min(1)
    informed=priced.min(2).mean(1)
    gap=shared-informed
    assert np.all(gap>=-1e-9)
    # Applied predeclared first actions can be inferior to the empirical best.
    each=z@np.array([1-P,P])
    chosen=(np.stack((each[:,0,0,1],each[:,0,1,0],each[:,1,0,0],each[:,1,1,1]),axis=-1)
            .reshape(len(z),2,2).mean(2))
    shared_all_gt=each.mean(2).min(2)
    clairvoyant=(shared_all_gt-chosen).mean(0)
    fixed_gap=shared-chosen.mean(0)
    base=q0.mean(0);step=q1.mean(0)-base
    expected=np.array([[-1,1],[1,-1]])
    edges=sorted({0.,1.,*(float(-b/d) for b,d in zip(base.flat,step.flat) if d and 0< -b/d < 1)})
    windows=[[a,b] for a,b in zip(edges,edges[1:]) if np.all((base+step*((a+b)/2))*expected>1e-9)]
    return {'N':len(z),'p':P,'failure_bill':F,'stats':dict(stats),
            'floor_labels_123none':{name:[truths[name,k] for k in (1,2,3,0)] for name in ORDERS},
            'cell_axes':[list(DIRECTIONS),list(ORDERS)],
            'need_origin_if_ordered':[[total_need[d,n] for n in ORDERS] for d in DIRECTIONS],
            'd0':q0.mean(0).tolist(),'d1':q1.mean(0).tolist(),'mixed':margins.tolist(),
            'post_hoc_priority_interaction':interaction,'conditional_SE':se,'simultaneous':simultaneous,'four_sign_open_windows':windows,
            'predictive_rule_shared_minus_semantic':fixed_gap.tolist(),
            'clairvoyant_layout_shared_minus_semantic':clairvoyant.tolist(),'per_route_shared_regret':gap.tolist(),
            'best_route_only_regret_equal_weights':float(gap.mean())}

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--dev',action='store_true')
    args=parser.parse_args()
    output=audit(HERE/('dev_raw' if args.dev else 'test_raw'))
    encoded=json.dumps(output,indent=2)+'\n'
    if not args.dev:
        (HERE/'independent.json').write_text(encoded)
    print(encoded)

if __name__=='__main__':
    main()
