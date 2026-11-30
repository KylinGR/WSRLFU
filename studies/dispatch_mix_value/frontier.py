"""All cargo-prior breakpoints of the trained two-wing, finite action problem."""
from collections import defaultdict
from itertools import combinations, product
import json
import numpy as np
from analyze import HERE, read, symbols, penalty, DIRECT, ORDERS

ROUTES = [(p,p) for p in DIRECT] + list(product(('s_pass','s_wait','s_descend'),repeat=2))

def intersections(lines,lo,hi):
    cuts = {lo,hi}
    for a,b in combinations(lines,2):
        d=a-b
        if abs(d[1]-d[0])>1.e-10:
            p=-d[0]/(d[1]-d[0])
            if lo+1.e-10<p<hi-1.e-10:
                cuts.add(p)
    return sorted(cuts)

def solve(rows, order):
    grouped=defaultdict(list)
    for row in rows:
        grouped[symbols(row)].append(row)
    # Intercepts are conditional-class sums; the completely crossed design has equal class sizes.
    report_cost={}
    for k,rs in grouped.items():
        report_cost[k]=np.array([[sum(penalty(r,a,order) for r in rs if r['c']==c) for c in (0,1)] for a in (-1,0,1)])
    terminal_cuts=sorted({p for lines in report_cost.values() for p in intersections(lines,.5,1.)})
    pieces=[]
    for lo,hi in zip(terminal_cuts,terminal_cuts[1:]):
        if hi-lo<1.e-10:continue
        p=(lo+hi)/2;mix=np.array([1-p,p])
        report={k:int(np.argmin(lines@mix))-1 for k,lines in report_cost.items()}
        lines=[]
        for route in ROUTES:
            coeff=np.zeros(2);n=np.zeros(2)
            for r in rows:
                if r['path']!=route[r['side'] if r['path'].startswith('s_') else 0]:continue
                c=r['c'];coeff[c]+=r['time']+penalty(r,report[symbols(r)],order);n[c]+=1
            assert n[0]==n[1] and n[0]>0
            lines.append(coeff/n)
        bounds=intersections(lines,lo,hi)
        for l,h in zip(bounds,bounds[1:]):
            if h-l<1.e-10:continue
            mid=(h+l)/2
            ix=int(np.argmin(np.asarray(lines)@np.array([1-mid,mid])))
            route=ROUTES[ix]
            if pieces and pieces[-1]['side0_side1_routes']==list(route):
                pieces[-1]['until_prior']=h
            else:
                pieces.append({'from_prior':l,'until_prior':h,'side0_side1_routes':list(route)})
    return pieces

if __name__=='__main__':
    rows=read('rgb_alias_option/fit_records.json')
    d={o:solve(rows,o) for o in ORDERS}
    (HERE/'exact_training_frontier.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
