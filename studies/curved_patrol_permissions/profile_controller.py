"""Warm planning and action-interface measurements on the recorded Go2 decision model."""
import argparse
from pathlib import Path
import random
import statistics
from time import perf_counter

import numpy as np

from study import HERE, Branches, SequenceGame, compile_plans, coefficients, allowed, solve, get, put


def make_dispatcher(game, x):
    table = []
    for (parent, lookup, *_rest) in game.info:
        inbound = 1. if parent is None else x[parent]
        if inbound > 1e-11:
            weights = [(act, x[j] / inbound) for act,j in lookup.items() if x[j] > 1e-12]
            assert abs(sum(w for _,w in weights)-1.) < 1e-8
            names = [act for act,_ in weights]
            cumulative = np.cumsum([w for _,w in weights]).tolist()
            cumulative[-1] = 1.
            table.append((names,cumulative))
    return table


def dispatch(table, index, rng):
    names,cumulative=table[index]
    n=rng.random()
    for act,limit in zip(names,cumulative):
        if n<limit:
            return act
    raise AssertionError("invalid distribution")


def timing(out):
    import os
    model=Branches("fit"); extra={}
    for clock in ("free-clock","late12"):
        sets={"network_model":[], "reference":[], "curved_full_solve":[], "action_lookup_allocation":[],
              "one_dispatch_decision_microseconds":[]}
        for run in range(7):
            t=perf_counter();game=SequenceGame(model,clock,8);sets["network_model"].append(perf_counter()-t)
            t=perf_counter();plans,_=compile_plans(game);c=coefficients(game);ref=c@plans.T
            sets["reference"].append(perf_counter()-t)
            t=perf_counter();x,_=solve(game,allowed(game,"both"),c,ref,"disk")
            sets["curved_full_solve"].append(perf_counter()-t)
            t=perf_counter();table=make_dispatcher(game,x);sets["action_lookup_allocation"].append(perf_counter()-t)
            # Include deterministic histories as well as randomized histories. No packet parsing, estimation or motor control.
            rng=random.Random(1729+run);n=100000;t=perf_counter()
            for i in range(n):
                dispatch(table,i%len(table),rng)
            sets["one_dispatch_decision_microseconds"].append((perf_counter()-t)/n*1e6)
        extra[clock] = {k:dict(median=statistics.median(v), min=min(v),max=max(v),n=len(v)) for k,v in sets.items()}
    put(out/"warm_timing.json",dict(clocks=extra,fit_branches=576,fee=8,domain="disk",threads=os.environ["OPENBLAS_NUM_THREADS"]))
    print(extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=HERE)
    timing(p.parse_args().out)
