"""Cross-check every curved certificate by independently discovering an exact value envelope."""
from collections import Counter
import argparse
import math
from pathlib import Path

import numpy as np

from study import HERE, Branches, SequenceGame, CLOCKS, DOMAINS, PERMISSIONS, POINTS, INDEX, get, put, digest


class DirectPlanner:
    def __init__(self, game, permission="both"):
        self.n = len(game.columns)
        self.rows = []
        for row in range(len(game.b)):
            terms = game.flow[row]
            parent = next((k for k,v in terms.items() if v < 0), None)
            candidates=[]
            for col,v in terms.items():
                if v < 0:
                    continue
                key=game.columns[col]
                last=key[-1]
                if last.startswith("read"):
                    moved=any(s.startswith("side=") for s in key[:-1])
                    if permission == "no_upper" and last=="read1" or permission=="no_lower" and last=="read0":
                        continue
                    if permission=="both_early_only" and moved or permission=="both_late_only" and not moved:
                        continue
                candidates.append(col)
            self.rows.append((parent,np.array(candidates)))

    def minimize(self, costs, want_plan=False):
        v=costs.copy()
        chosen=[]
        for par,acts in reversed(self.rows):
            action=acts[np.argmin(v[acts])]
            if want_plan:
                chosen.append((par,action))
            if par is not None:
                v[par]+=v[action]
            else:
                value=v[action]
        if not want_plan:
            return float(value)
        policy=np.zeros(self.n)
        for par,j in reversed(chosen):
            if par is None or policy[par]:
                policy[j]=1.
        return value,policy


def closed_polygon(poly, normal):
    if not poly:
        return []
    def signed(p):
        return normal[0]+p@normal[1:]
    result=[]
    prev=poly[-1];fp=signed(prev)
    for cur in poly:
        fc=signed(cur)
        inner_prev,inner_cur=fp<=1e-10,fc<=1e-10
        if inner_prev!=inner_cur:
            t=min(1.,max(0.,fp/(fp-fc)))
            result.append(prev+(cur-prev)*t)
        if inner_cur:
            result.append(cur)
        prev,fp=cur,fc
    return result


def reference_envelope(planner, coefficients):
    square=[np.array(p) for p in [(0.,0.),(.5,0.),(.5,.5),(0.,.5)]]
    def best(p):
        a=np.r_[1,p]
        val,row=planner.minimize(a@coefficients,True)
        return val,coefficients@row
    frontier=[best(s)[1] for s in square]
    frontier=list({tuple(v.round(10)):v for v in frontier}.values())
    points=0
    while True:
        discoveries=[]
        for plane in frontier:
            cell=square
            for other in frontier:
                cell=closed_polygon(cell, plane-other)
            for p in cell:
                val,candidate=best(p)
                points+=1
                if np.r_[1,p]@plane - val>1e-8:
                    discoveries.append(candidate)
        if not discoveries:
            return np.stack(frontier),points
        old=len(frontier)
        frontier=list({tuple(v.round(10)):v for v in [*frontier,*discoveries]}.values())
        assert old<len(frontier)<=100


def design(domain):
    if domain=="box":
        return np.array(POINTS[:4]),None
    if domain=="shared":
        return np.array([[0.,0.],[.5,.5]]),None
    rho={"positive":.8,"negative":-.8,"disk":0.}[domain]
    # Symmetric eigensquare root with a different orientation than the actor's Cholesky parameterization.
    eig=np.array([[1,1],[1,-1]])/math.sqrt(2.)
    transfer=.25*eig@np.diag(np.sqrt([1+rho,1-rho]))@eig.T
    return None,transfer


def separated(diff,domain):
    vertices,T=design(domain)
    if vertices is not None:
        costs=diff[:,0,None]+diff[:,1:]@vertices.T
        return float(costs.max())
    rotated=diff[:,1:]@T
    phases=np.arctan2(rotated[:,1],rotated[:,0])
    peak=diff[:,0]+diff[:,1:].sum(axis=1)*.25+np.sum(rotated*np.c_[np.cos(phases),np.sin(phases)],axis=1)
    return float(peak.max())


def polygon_bounds(diff,domain):
    _,T=design(domain)
    n=256
    phi=2*np.pi*np.arange(n)/n
    def peak(theta,radius):
        v=.25+radius*np.c_[np.cos(theta),np.sin(theta)]@T
        return float(np.max(diff[:,0,None]+diff[:,1:]@v.T))
    return peak(phi,1.),peak(phi+np.pi/n,1./np.cos(np.pi/n))


def flatten(game,d):
    x=np.array([d.get("/".join(k),0.) for k in game.columns])
    assert np.max(abs(game.A@x-game.b))<1e-7
    return x


def check(out):
    fit,test,deploy=(get(out/f) for f in ("fit.json","results.json","frozen.json"))
    base=get(HERE.parent/"archive_permission_value"/"fit.json")
    assert digest(out/"frozen.json")==fit["controller_sha256"]==test["frozen_sha256"]
    error=Counter(); n_checks=Counter(); worst_poly=0.; separators=0
    for split in ("fit","test"):
        data=Branches(split)
        for clock in CLOCKS:
            game=SequenceGame(data,clock,8);known=DirectPlanner(game)
            c=game.total[:,INDEX["loss"]]
            # Derive from an independent set of native parameter points (the center, both axes, and the mixed corner).
            X=np.c_[np.ones(len(POINTS)),POINTS]
            coeff=np.linalg.lstsq(X,c,rcond=None)[0]
            assert np.max(abs(X@coeff-c))<1e-9
            refs,vertices=reference_envelope(known,coeff);separators+=vertices
            source=fit if split=="fit" else test
            for domain in DOMAINS:
                for perm in PERMISSIONS:
                    classdef=DirectPlanner(game,perm)
                    row=source["clocks"][clock]["domains"][domain][perm]
                    x=flatten(game,deploy[clock][domain][perm])
                    for par,acts in classdef.rows:
                        inbound=1. if par is None else x[par]
                        assert abs(sum(x[acts])-inbound)<1e-8
                    diff=coeff@x-refs
                    actual=separated(diff,domain)
                    value=row["high"] if split=="fit" else row["hindsight_excess"]
                    error["primal"]=max(error["primal"],abs(actual-value));n_checks["upper"]+=1
                    if domain in ("disk","negative","positive"):
                        lo,hi=polygon_bounds(diff,domain)
                        assert lo-1e-7<=actual<=hi+1e-7
                        worst_poly=max(worst_poly,hi-lo);n_checks["polygons"]+=1
                    if split=="fit":
                        q=np.array(row["adversary"]);states=np.array(row["states"])
                        assert abs(q.sum()-1.)<1e-8 and min(q)>-1e-8
                        powers=np.c_[np.ones(len(states)),states]
                        values=np.array([known.minimize(v@coeff) for v in powers])
                        direct=classdef.minimize((q@powers)@coeff)-q@values
                        error["dual"]=max(error["dual"],abs(direct-row["low"]));n_checks["lower"]+=1
                        if domain=="box":
                            gold=base["conditions"][clock+"/8"]["permissions"][perm]["regret"]
                            error["box"]=max(error["box"],abs(actual-gold))
                    else:
                        ds=deploy[clock][domain]
                        for pair,ref,stored in zip(ds["panel"],ds["reference"],row["fitted_reference_panel_excess"]):
                            refx=flatten(game,ref)
                            refval=np.r_[1,pair]@coeff@(x-refx)
                            error["test_panel"]=max(error["test_panel"],abs(refval-stored));n_checks["test_panel"]+=1
    assert max(error.values())<1e-6
    info=dict(numeric_errors=dict(error),checks=dict(n_checks),certified_cell_vertices=separators,
              largest_polygon_width=worst_poly,fit_test_distinct=True)
    put(out/"verification.json",info)
    print(info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    check(p.parse_args().out)
