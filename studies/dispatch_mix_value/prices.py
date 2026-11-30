"""Price sensitivity on original independent 18 calibration and 36 test layouts."""
from collections import defaultdict
from itertools import product
import json
import numpy as np
from analyze import HERE, read, symbols, DIRECT, ROOTS, ORDERS

routes = [(a,a) for a in DIRECT] + list(product(('s_pass','s_wait','s_descend'), repeat=2))

def fit_eval(train, test, prior, missed, wrong, order):
    def price(r,y):
        if y == -1 or not r['ok']:
            return missed
        return wrong * (y != r['c'] or (order=='signed' and not (r['source'] and r['obs']==y)))
    def weight(r):
        return prior if r['c'] else 1-prior
    costs=defaultdict(lambda: np.zeros(3))
    for r in train:
        costs[symbols(r)] += weight(r)*np.array([price(r,y) for y in (-1,0,1)])
    labels = {k:int(np.argmin(c))-1 for k,c in costs.items()}
    def score(rs,route):
        total=mass=supported=0.
        for r in rs:
            if r['path']!=route[r['side'] if r['path'].startswith('s_') else 0]:continue
            y=labels.get(symbols(r),-1); w=weight(r)
            mass+=w;total+=w*(r['time']+price(r,y))
            supported+=w*(r['ok'] and r['source'] and r['obs']==y==r['c'])
        return total/mass,supported/mass
    pols={}
    for root in ROOTS:
        options=[r for r in routes if (r[0].startswith('s_') if root=='side' else r[0]==root)]
        route=min(options,key=lambda r:score(train,r)[0])
        tr=score(train,route);te=score(test,route)
        pols[root]=dict(route=route,fit=tr[0],test=te[0],supported=te[1])
    return pols

def main():
    train=read('rgb_alias_option/fit_records.json');test=read('live_contract_choice/test_records.json')
    out=[]
    for p,m,ratio in product((.5,.75,.875,.95),(15.,30.,60.,90.,120.,180.),(1.,1.5,2.,4.,8.)):
        w=ratio*m; plans={o:fit_eval(train,test,p,m,w,o) for o in ORDERS}
        a={o:min(ROOTS,key=lambda r:plans[o][r]['fit']) for o in ORDERS}
        common=min(ROOTS,key=lambda r:sum(plans[o][r]['fit'] for o in ORDERS))
        dt=.5*sum(plans[o][common]['test']-plans[o][a[o]]['test'] for o in ORDERS)
        out.append(dict(drum=p,miss=m,wrong=w,ratio=ratio,root=a,common=common,saved=dt,policies=plans))
    charged=next(r for r in out if [r[k] for k in ('drum','miss','ratio')]==[.875,90.,2.])
    assert abs(charged['saved']-2.493)<.001 and len(out)==120
    (HERE/'price_grid.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(r['miss'],r['root'],round(r['saved'],2)) for r in out if r['drum']==.875 and r['ratio']==2.])
    print(sum(r['root']['signed']!=r['root']['forecast'] for r in out),'of',len(out))
if __name__=='__main__':main()
