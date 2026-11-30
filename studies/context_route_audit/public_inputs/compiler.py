"""Exact feasibility of actually selected citations on a static, mandatory-read route.

Graph is an undirected dict {vertex: {neighbor: cost}}, with nonnegative finite costs.
Each ranked pair is (proof_id, iterable_of_required_vertices); earlier wins.
Functions returning costs use infinity for a proof that can never be selected.
"""
from heapq import heappop, heappush
from math import inf, isfinite
from functools import lru_cache


def prepared(graph,start,end,ranked):
    if start not in graph or end not in graph: raise ValueError('Unknown start or delivery vertex')
    items=[(key,frozenset(required)) for key,required in ranked]
    if len({key for key,_ in items})!=len(items):raise ValueError('Duplicate proof identifiers')
    if any(required-graph.keys() for _,required in items):raise ValueError('Unknown proof vertex')
    for v,nbr in graph.items():
        for u,w in nbr.items():
            if u==v or not isfinite(w) or w<0 or graph.get(u,{}).get(v)!=w:
                raise ValueError('A symmetric nonnegative undirected simple graph is required')
    return items


def tree_costs(graph,start,end,ranked):
    """One mandatory connected closure per active proof; no route or power-set enumeration."""
    ranked=prepared(graph,start,end,ranked)
    parents={start:None};distance={start:0};incoming={start:0};stack=[start]
    while stack:
        v=stack.pop()
        for u,w in graph[v].items():
            if u in parents:continue
            parents[u]=v;distance[u]=distance[v]+w;incoming[u]=w;stack.append(u)
    if len(parents)!=len(graph) or sum(map(len,graph.values()))!=2*(len(graph)-1):
        raise ValueError('tree_costs needs one connected tree')
    out={};prior=[]
    for key,vertices in ranked:
        closure={start};edge_sum=0
        for terminal in (*vertices,end):
            v=terminal
            while v not in closure:
                closure.add(v);edge_sum+=incoming[v];v=parents[v]
        if any(other.issubset(closure) for other in prior):
            out[key]=inf
        else:
            out[key]=2*edge_sum-distance[end]
        prior.append(vertices)
    return out


def tree_choices(graph,s,d,B,ranked):
    return {p for p,c in tree_costs(graph,s,d,ranked).items() if isfinite(c) and c<=B}


def blocker_sets(competitors,required):
    """Enumerate sufficient blockers without forbidding any required vertex."""
    blockers={frozenset()}
    for other in competitors:
        can_block=other-required
        if not can_block:return set()
        next_sets=set()
        for old in blockers:
            if old&can_block:next_sets.add(old)
            else:next_sets.update(old|{v} for v in can_block)
        blockers=next_sets
    return blockers


def shortest_visiting_walk(graph,start,end,must,forbidden):
    needed=tuple(sorted(must-{start,end}))
    terminals=(start,*needed,end)
    def shortest(source):
        dist={source:0}; queue=[(0,source)]
        while queue:
            cost,v=heappop(queue)
            if cost!=dist[v]:continue
            for u,length in graph[v].items():
                val=cost+length
                if u not in forbidden and val<dist.get(u,inf):
                    dist[u]=val;heappush(queue,(val,u))
        return dist
    distances={a:shortest(a) for a in set(terminals)}
    @lru_cache(None)
    def remaining(v,mask):
        if not mask:return distances[v].get(end,inf)
        best=inf
        pending=mask
        while pending:
            bit=pending&-pending
            u=needed[bit.bit_length()-1]
            best=min(best,distances[v].get(u,inf)+remaining(u,mask^bit))
            pending^=bit
        return best
    return remaining(start,(1<<len(needed))-1)


def graph_costs(graph,start,end,ranked):
    """Exact cyclic-graph control using blockers and terminal Held--Karp recursion."""
    items=prepared(graph,start,end,ranked)
    prior=[];out={}
    for key,required in items:
        mandatory=required|{start,end}
        blocks=blocker_sets(prior,mandatory)
        out[key]=min((shortest_visiting_walk(graph,start,end,required,blocked)
                      for blocked in blocks),default=inf)
        prior.append(required)
    return out


def graph_choices(graph,s,d,B,ranked):
    return {p for p,c in graph_costs(graph,s,d,ranked).items() if isfinite(c) and c<=B}
