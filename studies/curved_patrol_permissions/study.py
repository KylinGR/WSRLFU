"""Reoptimize priced Go2 reads over curved sets of fixed latent mismatch parameters."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive_permission_value"))
from run import allowed, save_vector, load_vector
sys.path.insert(0, str(HERE.parent / "modern_robust_comparator"))
from plans import Branches, SequenceGame, INDEX, POINTS, compile_plans

DOMAINS = ("box", "shared", "disk", "negative", "positive")
PERMISSIONS = ("both", "both_early_only", "both_late_only", "no_upper", "no_lower")
CLOCKS = ("free-clock", "late12")
CENTER = np.full(2, .25)
GAP = 8e-8
RHO = {"disk": 0., "negative": -.8, "positive": .8}
LP = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


def put(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def get(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def panel(domain, n):
    if domain == "box":
        return np.array(POINTS[:4])
    if domain == "shared":
        return np.array([[0., 0.], [.5, .5]])
    phase = 2 * np.pi * np.arange(n) / n
    circle = np.column_stack((np.cos(phase), np.sin(phase)))
    rho = RHO[domain]
    L = np.linalg.cholesky(np.array([[1., rho], [rho, 1.]]))
    return CENTER + .25 * circle @ L.T


def support_points(domain, slopes):
    if domain == "box":
        return CENTER + .25 * np.sign(slopes)
    if domain == "shared":
        return CENTER + .25 * np.repeat(np.sign(slopes.sum(axis=1))[:, None], 2, axis=1)
    rho = RHO[domain]
    Q = np.array([[1., rho], [rho, 1.]])
    tilted = slopes @ Q
    norm = np.sqrt(np.maximum(np.sum(tilted * slopes, axis=1), 0.))
    return CENTER + .25 * tilted / np.where(norm > 0, norm, 1.)[:, None]


def coefficients(game):
    c = game.total[:, INDEX["loss"]]
    planes = np.stack([c[0], 2 * (c[2]-c[0]), 2 * (c[1]-c[0])])
    assert np.max(np.abs(at(planes, POINTS) - c)) < 1e-9
    return planes


def at(planes, states):
    states = np.atleast_2d(states)
    return planes[0] + states @ planes[1:]


def separate(plane, reference, domain):
    diff = plane[:, None] - reference
    worst = support_points(domain, diff[1:].T)
    score = diff[0] + np.sum(worst * diff[1:].T, axis=1)
    k = int(np.argmax(score))
    return float(score[k]), worst[k]


def linear_game(game, feasible, costs, refvalues):
    n = len(feasible)
    eq = hstack((game.A, csr_matrix((len(game.b), 1))), format="csr")
    ub = hstack((csr_matrix(costs), -np.ones((len(refvalues), 1))), format="csr")
    sol = linprog(np.r_[np.zeros(n), 1.], A_ub=ub, b_ub=refvalues, A_eq=eq, b_eq=game.b,
                  bounds=[(0., float(m)) for m in feasible] + [(None, None)], method="highs", options=LP)
    assert sol.success, sol.message
    return sol.x[:-1], sol.fun, -sol.ineqlin.marginals


def solve(game, feasible, coeff, reference, domain):
    points = panel(domain, 4).tolist()
    for _ in range(100):
        costs = at(coeff, points)
        refvalues = at(reference, points).min(axis=1)
        x, low, q = linear_game(game, feasible, costs, refvalues)
        high, witness = separate(coeff @ x, reference, domain)
        if high - low <= GAP:
            assert -1e-7 < high-low
            return x, dict(low=float(low), high=high, adversary=q.tolist(), states=points,
                           worst=witness.tolist(), iterations=len(points)-len(panel(domain, 4))+1)
        assert min(np.max(abs(witness - np.asarray(points)), axis=1)) > 1e-11
        points.append(witness.tolist())
    raise RuntimeError("unresolved semi-infinite game")


def fit(out):
    stamp = time.perf_counter
    start = stamp()
    data = Branches("fit")
    timing = {"load_branches_seconds": stamp()-start, "clocks": {}, "machine": platform.machine(),
              "cpu": next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), "numpy_threads": os.environ.get("OPENBLAS_NUM_THREADS")}
    summary, deploy = {}, {}
    for clock in CLOCKS:
        t = stamp()
        game = SequenceGame(data, clock, 8)
        ts = {"build_tree_seconds": stamp()-t, "solves": {}}
        t = stamp()
        plans, info = compile_plans(game)
        ts["reference_compile_seconds"] = stamp()-t
        coeff = coefficients(game)
        reference = coeff @ plans.T
        records, controllers = {}, {}
        for domain in DOMAINS:
            ds = {}
            states = np.vstack([CENTER, panel(domain, 16)])
            decisions = at(reference, states).argmin(axis=1)
            controllers[domain] = {"panel": states.tolist(), "reference": [save_vector(game, plans[i]) for i in decisions]}
            for permission in PERMISSIONS:
                t = stamp()
                x, result = solve(game, allowed(game, permission), coeff, reference, domain)
                ts["solves"][f"{domain}/{permission}"] = stamp()-t
                ds[permission] = result
                controllers[domain][permission] = save_vector(game, x)
            for permission,row in ds.items():
                row["permission_value"] = row["high"] - ds["both"]["high"]
                box = load_vector(game, controllers["box"][permission], allowed(game, permission))
                boxvalue = separate(coeff @ box, reference, domain)[0]
                row["enclosing_box_controller_excess_on_domain"] = boxvalue
                row["cost_of_box_design"] = boxvalue-row["high"]
                assert row["cost_of_box_design"] >= -2*GAP
            records[domain] = ds
        summary[clock]={"reference_compilation":info, "domains":records}
        deploy[clock]=controllers
        timing["clocks"][clock]=ts
    put(out/"frozen.json",deploy)
    put(out/"fit.json",dict(clocks=summary, controller_sha256=digest(out/"frozen.json"),
                            protocol_sha256=digest(HERE/"PROTOCOL.md"), branches=len(data.branches)))
    put(out/"timing.json",timing)


def score(out):
    fit=get(out/"fit.json")
    assert fit["controller_sha256"]==digest(out/"frozen.json")
    deploy=get(out/"frozen.json")
    data=Branches("test")
    summary={}
    for clock in CLOCKS:
        game=SequenceGame(data, clock, 8)
        coeff=coefficients(game)
        plans, info=compile_plans(game)
        reference=coeff @ plans.T
        groups={}
        for domain, ds in deploy[clock].items():
            refs=np.stack([load_vector(game,d,allowed(game,"both")) for d in ds["reference"]])
            panelcost=at(coeff,ds["panel"])
            refvals=np.sum(panelcost*refs,axis=1)
            rows={}
            for permission in PERMISSIONS:
                x=load_vector(game, ds[permission], allowed(game,permission))
                worst,state=separate(coeff @ x, reference, domain)
                panel_excess=panelcost @ x - refvals
                rows[permission]=dict(hindsight_excess=worst, hindsight_worst=state.tolist(),
                                      fitted_reference_panel_excess=panel_excess.tolist(),
                                      fitted_reference_panel_max=float(max(panel_excess)))
            for row in rows.values():
                row["hindsight_difference"]=row["hindsight_excess"]-rows["both"]["hindsight_excess"]
                row["panel_difference"]=row["fitted_reference_panel_max"]-rows["both"]["fitted_reference_panel_max"]
            groups[domain]=rows
        summary[clock]=dict(reference_compilation=info,domains=groups)
    put(out/"results.json",dict(clocks=summary, frozen_sha256=digest(out/"frozen.json"), branches=len(data.branches)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["fit","test"]);p.add_argument("--out",type=Path,default=HERE)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    (fit if a.stage=="fit" else score)(a.out)
