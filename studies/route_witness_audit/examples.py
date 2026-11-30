"""Designed falsification controls for route reachability, actual citations and changing thresholds."""
from itertools import product
import json
from math import ceil
from fractions import Fraction

from compiler import graph_choices,tree_choices
from verify import graph_of,exact_states


def selected(mask,ranked):
    for key,dep in ranked:
        if all(mask>>v&1 for v in dep):return key
    return None


def outcomes(masks,menu):
    return {p for m in masks if (p:=selected(m,menu)) is not None}


def rank(scores,alpha,sentinel):
    k=ceil((len(scores)+1)*(1-alpha))
    return sorted(scores)[k-1] if k<=len(scores) else sentinel


def cal_bad(unsafe):return max([i+1 for i,x in enumerate(unsafe) if x]+[0])


def controls():
    # Two atomic target signs are positive; only the first box is correctly localized.
    # The supported global answer 'some target exists' is true on every path.
    line=graph_of(4,[(0,1,1),(1,2,1),(2,3,1)])
    ranking=[('located',{1}),('mislocalized',{2})]
    masks=[m for m,c in exact_states(line,0)[3].items() if c<=3]
    free=[m for m in range(16) if m&9==9]
    true_curve=([False,False]);route_curve=([False,False])
    free_curve=[('mislocalized' in outcomes(free,ranking)),False]
    raw_curve=[any(m&(1<<2) for m in masks),False]
    assert outcomes(masks,ranking)==tree_choices(line,0,3,3,ranking)=={'located'}
    assert free_curve==raw_curve==[True,False]
    assert 'mislocalized' in outcomes(free,ranking)
    cutoffs={k:rank([cal_bad(c)]*19,Fraction(1,20),1) for k,c in
             [('truth',true_curve),('route_provenance',route_curve),('all_subsets',free_curve),('route_inventory',raw_curve)]}
    outcomes_per_unit={k:int(v==0) for k,v in cutoffs.items()}
    assert outcomes_per_unit=={'truth':1,'route_provenance':1,'all_subsets':0,'route_inventory':0}
    # A globally shortest s--d path crosses the higher-priority good witness.
    # A longer s--d path reaches the same bad witness without the good one.
    diamond=graph_of(4,[(0,1,1),(1,3,1),(0,2,1),(2,3,2)])
    ranking2=[('located',{1}),('mislocalized',{3})]
    bycost=exact_states(diamond,0)[3]
    shortest=outcomes([m for m,c in bycost.items() if c==min(bycost.values())],ranking2)
    allchoices=outcomes([m for m,c in bycost.items() if c<=3],ranking2)
    assert shortest=={'located'} and allchoices==graph_choices(diamond,0,3,3,ranking2)=={'located','mislocalized'}
    # Candidate identity can depend on evidence not among its declared prerequisites.
    tree=graph_of(3,[(0,1,1),(1,2,1)])
    def context_select(m):return 'mislocalized' if m&4 else 'located'
    feasible=[m for m,c in exact_states(tree,0)[1].items() if c<=3]
    assert context_select(3)=='located' and {context_select(m) for m in feasible}=={'located','mislocalized'}
    # At every level the menu shrinks and ordering is fixed, but witnesses can switch.
    path=graph_of(5,[(0,1,1),(1,2,1),(2,3,1),(3,4,1)])
    p=[('clean0',{1}),('bad',{2}),('clean2',{3})]
    curve=['bad' in tree_choices(path,0,4,4,p[j:]) for j in range(4)]
    assert curve==[False,True,False,False]
    bag=[curve]*10+[[True,False,False,False]]*10; fail={}
    for name,scorer in [('first_safe',lambda c:c.index(False)),('safe_suffix',cal_bad)]:
        fail[name]=sum(c[rank([scorer(z) for j,z in enumerate(bag) if j!=i],Fraction(1,20),3)] for i,c in enumerate(bag))
    assert fail=={'first_safe':10,'safe_suffix':0}
    return {'strict_decoys':{'calibration_units':19,'cutoffs':cutoffs,'issued_and_grounded_on_identical_unit':outcomes_per_unit},
            'cycle':{'selected_on_shortest':sorted(shortest),'selected_with_budget_3':sorted(allchoices),'truth_only_wrong':False,
                     'reachable_ungrounded':True,'deterministic_short_route_wrong':False},
            'without_contraction':{'closure_choice':context_select(3),'feasible_choices':sorted({context_select(m) for m in feasible})},
            'switch':{'route_unsafe':curve,'leave_one_out_failures_of_20':fail}}


if __name__=='__main__':print(json.dumps(controls(),indent=2,sort_keys=True))
