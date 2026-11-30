"""Finite-support proof checks. Stdout JSON. Does not read fitted or held-out data."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import math

import numpy as np

WORLDS=list(product(range(4), repeat=3))
ORDERS={'lowest':(0,1,2),'highest':(2,1,0)}

def answer(world, priority):
    return next((i+1 for i in ORDERS[priority] if world[i] != 0),0)

def laws():
    uniform=np.full(64,1/64)
    diagonal=np.array([.25 if w[0]==w[1]==w[2] else 0. for w in WORLDS])
    return {'independent':uniform,'correlated':(uniform+diagonal)/2,'known_diagonal':diagonal}

def transcripts(world,origin,keep):
    """Mandatory other sites can return an independent, uninformative erasure."""
    sites=[i for i in range(3) if i!=origin]
    for mask in product((0,1),repeat=2):
        mass=np.prod([keep[i] if take else 1-keep[i] for i,take in zip(sites,mask)])
        if mass:
            history=[None]*3
            for i,take in zip(sites,mask):
                if take: history[i]=world[i]
            yield tuple(history),mass

def posterior_fibers(law,origin,keep,priority):
    histories=defaultdict(Counter)
    for world,m in zip(WORLDS,law):
        if not m: continue
        for h,w in transcripts(world,origin,keep):
            histories[h][world]+=m*w
    for h,joint in histories.items():
        mass=sum(joint.values())
        label={answer(w,priority) for w in joint}
        group=defaultdict(Counter)
        for w,z in joint.items():
            group[w[origin]][answer(w,priority)]+=z
        yield h,mass,len(label)==1,group

def expected(law,origin,keep,priority,alpha,p,a,b,F):
    direct_start=a
    direct_pass=0.
    value=0.
    need=0.
    for _,mh,settled,origin_groups in posterior_fibers(law,origin,keep,priority):
        if settled:
            continue
        need+=mh
        # Calculate the actual price for each alternative by jointly summing over worlds.
        weighted_fallback=sum(sum(classes.values())*F for classes in origin_groups.values() if len(classes)>1)
        return_or_manual=min(mh*F,mh*b+weighted_fallback)
        direct_pass+=p*return_or_manual
        direct_start+=p*(alpha*weighted_fallback+(1-alpha)*return_or_manual)
        # Independent certificate calculation using output-support cardinality after each possible read.
        resolves=sum(sum(classes.values()) for classes in origin_groups.values() if len(classes)==1)/mh
        value+=mh*min(b,F*resolves)
    return direct_start-direct_pass,a-p*alpha*value,need

def minimized_query_cost(priority):
    # The compared trees have interchangeable named sites and equal independent priors.
    @lru_cache(None)
    def solve(history):
        relevant=[w for w in WORLDS if all(x is None or x==y for x,y in zip(history,w))]
        if len({answer(w,priority) for w in relevant})==1:
            return 0.
        values=[]
        for i,x in enumerate(history):
            if x is not None: continue
            child=[]
            for word in range(4):
                s=list(history);s[i]=word
                child.append(solve(tuple(s)))
            values.append(1+sum(child)/4)
        return min(values)
    return solve((None,None,None))

def main():
    clean={}
    max_error=0.
    total=0
    for lname,law in laws().items():
        clean[lname]={}
        for origin,priority,keep,alpha,p,F in product(
            (0,2),ORDERS,((1,1,1),(.8,.55,.9),(0,0,0)),(1.,.7,.2),
            (0.,.1,.25,.7,1.),(4.,50.,100.)):
            direct,theorem,need=expected(law,origin,keep,priority,alpha,p,1.5,50.,F)
            max_error=max(max_error,abs(direct-theorem));total+=1
            if keep==(1,1,1) and alpha==1. and F==100. and p==.25:
                clean[lname][f'{origin+1}/{priority}']={'need':need,'delta_at_a1_5_b50':direct}
    distributions={k:[sum(answer(w,k)==y for w in WORLDS)/64 for y in (1,2,3,0)] for k in ORDERS}
    # The same named rank interface is an order-conditioned bijection; on every possible partial history
    # the set of possible ranks is a relabeling of the exact possible physical floors.
    rank_distributions={}
    checked_partial=0
    for name,order in ORDERS.items():
        to_rank={0:0,**{site+1:i+1 for i,site in enumerate(order)}}
        rank_label=lambda w: next((i+1 for i,site in enumerate(order) if w[site]),0)
        rank_distributions[name]=[sum(rank_label(w)==j for w in WORLDS)/64 for j in (1,2,3,0)]
        for history in product((None,0,1),repeat=6):
            supp=[w for w in WORLDS if all(x is None or x==((w[j//2]>>(j%2))&1)
                                      for j,x in enumerate(history))]
            assert {to_rank[answer(w,name)] for w in supp}=={rank_label(w) for w in supp}
            checked_partial+=1
    assert rank_distributions['lowest']==rank_distributions['highest']
    entropy={k:-sum(p*math.log2(p) for p in probs) for k,probs in distributions.items()}
    tree_cost={k:minimized_query_cost(k) for k in ORDERS}
    assert abs(entropy['lowest']-entropy['highest'])<1e-12 and tree_cost['lowest']==tree_cost['highest']==1.3125
    assert max_error<1e-10
    for key,item in clean['independent'].items():
        highest_priority=key in ('1/lowest','3/highest')
        assert item['need']==(1. if highest_priority else 1/16)
    assert all(not item['need'] for item in clean['known_diagonal'].values())
    return {'checked_expected_bills':total,'largest_equation_error':max_error,'clean':clean,
            'checked_partial_history_bijections':checked_partial,
            'common_named_probabilities_ranks123none':rank_distributions,
            'named_probabilities_floors123none':distributions,'answer_entropy_bits':entropy,
            'optimal_expected_free_order_floor_budget':tree_cost}

if __name__=='__main__':
    print(json.dumps(main(),indent=2))
