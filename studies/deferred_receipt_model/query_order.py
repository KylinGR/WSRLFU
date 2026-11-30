from itertools import product
from pathlib import Path
import json
import numpy as np
from planner import LazySource
from recourse import root_gap
from domains import native
from independent import affine_policies,worst

HERE=Path(__file__).resolve().parent

def best_worst(g,l,h):
    root=len(g)-1;actions=len(g[root])
    mx=[max([0.]+[root_gap(g,root,a,b,l,h) for b in range(actions) if a!=b]) for a in range(actions)]
    k=int(np.argmin(mx))
    return float(mx[k]),k

def next_cell(g,s):
    choices=[]
    for j in range(len(s.lower)):
        if s.next[j]==len(s.prior) or abs(s.upper[j]-s.lower[j])<1e-10:continue
        c=s.orders[j][s.next[j]];p=s.prior[c]
        hazards=[]
        for y in [s.lo0[j],(s.lo0[j]+s.hi0[j])/2,s.hi0[j]]:
            l,h=s.interval();l[j]+=p*(y-s.lo0[j]);h[j]-=p*(s.hi0[j]-y)
            hazards.append(best_worst(g,l,h)[0])
        choices.append((float(np.mean(hazards)),max(hazards),j))
    return min(choices)[-1]

def run():
    g,cells,_=native();pol=affine_policies(g,2);summary={}
    for p in [.5,.875]:
        w=np.array([1-p,p]);st=LazySource(w,cells,[0.,0.],[90.,90.]);before=[]
        while True:
            z,k=best_worst(g,*st.interval());before.append(z)
            if z<1e-9:break
            st.request(next_cell(g,st))
        supported=[]
        for mask in product((0,1),repeat=4):
            opened=np.array(mask).reshape(2,2)
            known=(cells*opened)@w
            lo=known;hi=known+90*(1-opened)@w
            # Generic exact min-over-continuations versus every rival root.
            margins=[max(worst(pol[a],pol[b],lo,hi) for b in range(4) if a!=b) for a in range(4)]
            if min(margins)<1e-8:
                supported.append({'mask':mask,'best':int(np.argmin(margins)), 'rows':sum(mask)})
        m=min(v['rows'] for v in supported)
        summary[str(p)]={'actual_cells_read':st.cells_read,'worst_regret_before_each_query':before,
                         'certified_root':g[-1][k].name,'retrospective_minimum':m,
                         'all_retrospective_minimizers':[v for v in supported if v['rows']==m],
                         'available_zero_regret_subsets_out_of_16':len(supported)}
    (HERE/'query_order.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(summary)
if __name__=='__main__':run()
