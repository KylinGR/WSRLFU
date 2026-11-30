"""Exact-state oracle and small-graph exhaustive controls, independent of closure and terminal algorithms."""
import argparse
from collections import Counter
from heapq import heappop, heappush
from itertools import combinations
import json
from math import inf,isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

from compiler import graph_costs,tree_costs

HERE=Path(__file__).resolve().parent


def graph_of(n,edges):
    g={v:{} for v in range(n)}
    for v,u,w in edges:g[v][u]=g[u][v]=w
    return g


def exact_states(g,s):
    initial=(s,1<<s);costs={initial:0};queue=[(0,*initial)]
    while queue:
        cost,v,mask=heappop(queue)
        if cost!=costs[v,mask]:continue
        for u,w in g[v].items():
            key=u,mask|(1<<u);next_cost=cost+w
            if next_cost<costs.get(key,inf):
                costs[key]=next_cost;heappush(queue,(next_cost,*key))
    by_end={v:{} for v in g}
    for (v,m),cost in costs.items():by_end[v][m]=cost
    return by_end


def walk_states(g,s,budget):
    exact={v:{} for v in g}
    stack=[(s,1<<s,0)]
    while stack:
        v,m,cost=stack.pop()
        exact[v][m]=min(exact[v].get(m,inf),cost)
        for u,dist in g[v].items():
            if cost+dist<=budget:stack.append((u,m|(1<<u),cost+dist))
    return exact


def costs_from_masks(masks,ranked):
    candidates=[(pid,sum(1<<v for v in req)) for pid,req in ranked]
    scores={pid:inf for pid,_ in ranked}
    for mask,cost in masks.items():
        for pid,required in candidates:
            if required&mask==required:
                scores[pid]=min(cost,scores[pid]);break
    return scores


def menus(n,seed):
    rng=Random(seed)
    ds=[frozenset(rng.sample(range(n),rng.randint(1,min(3,n)))) for _ in range(6)]
    expiry=[rng.randrange(1,5) for _ in ds]
    for level in range(4):
        order=list(range(len(ds)));rng.shuffle(order)
        yield [(j,ds[j]) for j in order if expiry[j]>level]


def exhaustive():
    c=Counter()
    for n in range(2,6):
        pairs=tuple(combinations(range(n),2))
        for code in range(1,1<<len(pairs)):
            edges=[(v,u,1+(i+code)%3) for i,(v,u) in enumerate(pairs) if (code>>i)&1]
            g=graph_of(n,edges);states=exact_states(g,0)
            if any(not row for row in states.values()):continue
            tree=len(edges)==n-1;c['connected_graphs']+=1;c['trees']+=tree
            if n<=4:
                literal=walk_states(g,0,8)
                assert literal=={d:{m:v for m,v in tab.items() if v<=8} for d,tab in states.items()}
                c['literal_walk_graphs']+=1
            for d in g:
                for menu in menus(n,100000*n+code+911*d):
                    exact=costs_from_masks(states[d],menu)
                    generic=graph_costs(g,0,d,menu)
                    assert generic==exact,(g,d,menu,generic,exact)
                    c['graph_query_level_cells']+=1
                    c['proof_minima_checked']+=len(menu)
                    if tree:
                        assert tree_costs(g,0,d,menu)==exact
                        c['tree_query_level_cells']+=1
                    for b in (*range(2*n+1),3*n*n):
                        # Exact minima agreement implies all real-valued budgets too.
                        ids={k for k,cost in exact.items() if cost<=b}
                        assert ids=={k for k,cost in generic.items() if cost<=b}
                        c['budget_cells']+=1;c['empty_choice_cells']+=not ids
    return c


def scales():
    timings=[]; c=Counter()
    for n in (15,31,63,127,255,511,1023):
        tree=graph_of(n,[((i-1)//2,i,1+i%3) for i in range(1,n)])
        for p in (24,96):
            elapsed=[];state_sec=[];outputs=0
            for i in range(5):
                rng=Random(86371+n+p+i)
                ds=[frozenset(rng.sample(range(1,n),rng.randint(1,3))) for _ in range(p)]
                life=[rng.randrange(1,5) for _ in ds]
                if n==15:
                    t=perf_counter();states=exact_states(tree,0)[n-1];state_sec.append(perf_counter()-t)
                for level in range(4):
                    rank=list(range(p));rng.shuffle(rank)
                    menu=[(x,ds[x]) for x in rank if life[x]>level]
                    t=perf_counter();cost=tree_costs(tree,0,n-1,menu);elapsed.append(perf_counter()-t)
                    c['closure_checks']+=len(menu)
                    if n==15:assert costs_from_masks(states,menu)==cost
                    outputs+=sum(x<=40 for x in cost.values())
            timings.append(dict(n=n,candidates=p,mean_s=sum(elapsed)/len(elapsed),median_s=median(elapsed),
                        controls_20=outputs,exact_state_construction_s=median(state_sec) if state_sec else None))
    grids=[]
    for width,height,kind in [(6,1,'cycle6'),(9,1,'cycle9'),(4,2,'ladder4'),(6,2,'ladder6'),(3,3,'grid3'),(4,3,'grid4by3')]:
        n=width*height
        edges=[(i,i+1,1) for i in range(n) if i%width<width-1]+[(i,i+width,1) for i in range(n-width)]
        if height==1:edges.append((n-1,0,1))
        g=graph_of(n,edges);t=perf_counter();states=exact_states(g,0);state_time=perf_counter()-t
        durations=[];mins=0
        for i in range(5):
            for menu in menus(n,113532+n+i):
                menu=menu[:4];t=perf_counter();cost=graph_costs(g,0,n-1,menu);durations.append(perf_counter()-t)
                assert cost==costs_from_masks(states[n-1],menu);mins+=len(menu)
        grids.append(dict(graph=kind,n=n,state_costs=len(states[n-1]),exact_values=mins,
                          state_table_s=state_time,median_terminal_solver_s=median(durations)))
    return {'tree':timings,'cyclic':grids,'counts':dict(c)}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('exhaustive','scales'));a=p.parse_args()
    print(json.dumps(dict(exhaustive()) if a.action=='exhaustive' else scales(),indent=2,sort_keys=True))
