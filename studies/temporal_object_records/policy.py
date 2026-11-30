"""Policies receive explicit dated RGB or category-verifier callbacks, not the evaluator."""
from itertools import product
CONTRACTS={'persist':(1,1),'appear':(-1,1),'disappear':(1,-1)}

def answer(signs,req):
    if any(a and a!=b for a,b in zip(signs,req)):return -1
    return 1 if all(a==b for a,b in zip(signs,req)) else 0

def first(probabilities,req,fresh_cost):
    odds=[probabilities[j][-req[j]] / [1,fresh_cost][j] for j in (0,1)]
    return int(odds[1]>odds[0])

def dispatch(method,req,fresh_cost,prior,read,preview):
    if method=='copy_old':
        val=read(0);return answer([val,val],req)
    if method=='rgb_only':
        signs=[]
        for j in (0,1):
            p=preview(j);signs.append(1 if p[1]>=.8 else -1 if p[-1]>=.8 else 0)
        return answer(signs,req)
    order=0
    if method=='late':order=1
    elif method=='fit_prior':order=first([prior,prior],req,fresh_cost)
    elif method=='fit_old_rgb':order=first([preview(0),prior],req,fresh_cost)
    elif method=='fit_both_rgb':order=first([preview(0),preview(1)],req,fresh_cost)
    elif method not in ('early','full'):raise ValueError(method)
    signs=[0,0];signs[order]=read(order)
    if method=='full' or signs[order]!=-req[order]:signs[1-order]=read(1-order)
    return answer(signs,req)
