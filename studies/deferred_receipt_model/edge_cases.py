"""Boundaries involving two adaptive root arms and a cargo-dependent cue."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from planner import Arc,exact
from domains import group_identities
from independent import affine_policies,worst
from recourse import root_gap
HERE=Path(__file__).resolve().parent

def main():
    # Both root arms have subsequent decisions; checking only the vertices
    # would wrongly accept the first root everywhere in the box.
    g=[[Arc('a1',0.,(1.,)),Arc('a2',.5,(0.,))],
       [Arc('b1',.2,(.5,)),Arc('b2',.24,(.42,))],
       [Arc('a',0.,(0.,),((1.,0),)),Arc('b',0.,(0.,),((1.,1),))]]
    pol=affine_policies(g,1)
    v=worst(pol[0],pol[1],[0.],[1.])
    def difference(x):
        vals=exact(g,[x])[-1]
        return float(vals[0]-vals[1])
    assert max(difference(0),difference(1))<0<v
    assert root_gap(g,2,0,1,[0.],[1.]) is None
    rng=np.random.default_rng(885131);largest=0
    for i in range(120):
        k=2+int(i%7);groups=1+int(i%min(k,4))
        # Generate repeated known likelihood profiles rather than inferring
        # equality from samples. Opaque catalog relabeling must preserve value.
        base=rng.dirichlet([1.]*3,size=groups)
        m=base[np.arange(k)%groups]
        w=rng.dirichlet([1.]*k);cost=rng.uniform(0,90,(k,3))
        val=sum(min((w*m[:,y])@cost) for y in range(3))
        def grouped(w,m,z):
            gg=group_identities(m)
            return sum(min(sum(m[c[0],y]*(w[c]@z[c]) for c in gg)) for y in range(3))
        perm=rng.permutation(k)
        chk=grouped(w[perm],m[perm],cost[perm])
        largest=max(largest,abs(val-chk))
    assert largest<1e-9
    a={'two_adaptive_roots':{'endpoints':[difference(0),difference(1)],'at_half':difference(.5),
                            'exact_worst_excess':v,'special_case_refused':True},
       'profile_partition_plus_opaque_relabelings':120,'maximum_cost_error':largest}
    (HERE/'edge_cases.json').write_text(json.dumps(a,indent=2,sort_keys=True)+'\n')
    print(a)
if __name__=='__main__':main()
