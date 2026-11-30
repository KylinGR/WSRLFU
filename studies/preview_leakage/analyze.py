"""Exact reweighting of the six original native routes. Only NumPy is required."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from itertools import product
import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "rgb_alias_option"
PATHS = ("pass", "wait", "descend", "s_pass", "s_wait", "s_descend")
SINGLE = [(i, i) for i in range(6)]
# In gate zero the recorded side symbol is 1, in gate one it is 0.
SIGHTED = SINGLE[:3] + list(product(range(3, 6), repeat=2))
MENUS = {"six_masked": SINGLE, "three_direct": SINGLE[:3], "side_enabled": SIGHTED}
DELTAS = [0, .05, .1, .25, .5, .75, .9, .95, .99, .995, .999, 1]
CHANNELS = ("flagged", "symmetric")
EPS = 1e-10


def load(split, n):
    path = ORIGINAL / (split + "_records.json")
    rows = json.loads(path.read_text())
    assert len(rows) == n * 24
    idx = {(r['i'], r['c'], r['g'], r['path']): r for r in rows}
    assert len(idx) == len(rows)
    # Check that class cannot be inferred from missingness and that every
    # available cargo read identifies its own source in both folds.
    for i, g, p in product(range(n), range(2), PATHS):
        pair = [idx[i, c, g, p] for c in range(2)]
        for r in pair:
            assert r['ok'] and r['front'] == 0
            assert r['source'] == (r['obs'] != -1)
            assert r['obs'] == (-1 if not r['source'] else r['c'])
            assert r['side'] == (1 - g if p.startswith("s_") else -1)
        assert pair[0]['source'] == pair[1]['source']
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


def matrices(rows, cargo_one, signed, terminal=None):
    weights = [1 - cargo_one, cargo_one]
    def penalty(r, a):
        if not r['ok'] or a < 0:
            return 90
        if a != r['c'] or (signed and not (r['source'] and r['obs'] == a)):
            return 180
        return 0

    if terminal is None:
        # Fit on acquired terminal symbol. Confirm these decisions also optimize
        # every positive-support training cell after the gate is known.
        terminal = {}
        for obs in [-1, 0, 1]:
            relevant = [r for r in rows if r['obs'] == obs]
            risks = {a: sum(weights[r['c']] * penalty(r, a) for r in relevant)
                     for a in [-1, 0, 1]}
            terminal[obs] = min(risks, key=risks.get)
            for g, path in product(range(2), PATHS):
                group = [r for r in relevant if r['path'] == path and r['g'] == g]
                losses = [sum(weights[r['c']] * penalty(r, a) for r in group)
                          for a in [-1, 0, 1]]
                assert losses[terminal[obs]+1] <= min(losses)+EPS
    n = len(rows) // 24
    arr = np.empty((n, 2, 2, 6))
    for r in rows:
        arr[r['i'], r['c'], r['g'], PATHS.index(r['path'])] = r['time'] + penalty(r, terminal[r['obs']])
    pooled = np.average(arr.mean(axis=0), weights=weights, axis=0)
    return arr, pooled, terminal


def likelihoods(channel, d):
    if channel == 'flagged':
        return np.array([[1-d, 1-d], [d, 0.], [0., d]])
    hit = (1+d)/2
    return np.array([[hit, 1-hit], [1-hit, hit]])


def risk_by_plan(cost, plans):
    return np.array([[cost[0, left], cost[1, right]] for left, right in plans])


def policy_value(fit, test, plans, prior, channel, d):
    probabilities = likelihoods(channel, d) * [prior, 1-prior]
    fit_w = probabilities @ risk_by_plan(fit, plans).T
    val_w = probabilities @ risk_by_plan(test, plans).T
    # Allow only tiny tolerances for numerical ties; dispatch order is published.
    select = np.argmax(fit_w <= fit_w.min(axis=1, keepdims=True)+1e-12, axis=1)
    return float(val_w[np.arange(len(select)), select].sum()), select.tolist()


def partition(fit, plans, prior, channel):
    # Within each cell intersecting none of these affine fit risks, the
    # chosen plan for a given cue is constant; assessment risk is affine.
    risks = risk_by_plan(fit, plans).T
    a = (likelihoods(channel, 0)*[prior, 1-prior]) @ risks
    b = (likelihoods(channel, 1)*[prior, 1-prior]) @ risks
    out = {0., 1.}
    for signal in range(len(a)):
        for i in range(len(plans)):
            for k in range(i):
                f0 = a[signal, i] - a[signal, k]
                f1 = b[signal, i] - b[signal, k]
                if f0*f1 < 0:
                    out.add(round(float(f0/(f0-f1)), 14))
    return sorted(out)


def first_crossover(cuts, fn):
    frontier = []
    for x in cuts:
        if fn(x) <= EPS:
            frontier.append((x, True))
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b-a < 1e-11:
            continue
        q = (b-a)/3
        y1, y2 = fn(a+q), fn(a+2*q)
        lo, hi = 2*y1-y2, 2*y2-y1
        if min(lo, hi) > EPS:
            continue
        if lo <= EPS:
            frontier.append((a, fn(a) <= EPS))
        elif hi < -EPS:
            frontier.append((a+(b-a)*lo/(lo-hi), True))
    if not frontier:
        return None
    pos, attained = min(frontier, key=lambda item: (item[0], not item[1]))
    return {"infimum":pos, "attained":attained}


def solve_policy(fit, test, prior, channel):
    def risk(k, d):
        return policy_value(fit, test, MENUS[k], prior, channel, d)[0]
    ref = risk("side_enabled", 0.)
    cuts = sorted(set().union(*(partition(fit, v, prior, channel) for v in MENUS.values())))
    first = {}
    for k in ['three_direct','six_masked']:
        first[k+'_versus_original_side'] = first_crossover(cuts, lambda d: risk(k, d)-ref)
        first[k+'_versus_equally_informed_side'] = first_crossover(cuts, lambda d: risk(k, d)-risk('side_enabled', d))
    curve = []
    for d in DELTAS:
        r = {k:risk(k,d) for k in MENUS}
        curve.append({'delta':d, **r, 'masked_minus_original_side':r['six_masked']-ref,
                      'masked_minus_equally_informed_side':r['six_masked']-r['side_enabled']})
    return {'six_masked_root_at_full_reveal':[
                PATHS[SINGLE[s][0]] for s in policy_value(fit, test, SINGLE, prior, channel, 1.)[1][-2:]],
            'curve':curve, 'crossovers':first}


def concentrated(gap, weights, target):
    """Smallest weighted conditional TV if perfectly targeted at high-gap pairs."""
    if target <= EPS:
        return 0.
    if (gap*weights).sum()+EPS < target:
        return None
    used = 0.
    for i in np.argsort(-gap):
        if gap[i] <= EPS:
            break
        spend = min(weights[i],target/gap[i])
        target -= gap[i]*spend
        used += spend
        if target <= EPS:
            return float(used)
    return None


def oracle(arr, prior, cargo_one, benchmark):
    n = len(arr)
    pair = arr.reshape(-1,2,6)
    weights = np.tile([1-cargo_one, cargo_one], n)/n
    posterior = np.array([prior, 1-prior])
    out = {}
    for name, paths in [('six',slice(None)),('direct',slice(0,3))]:
        cost = pair[:,:,paths]
        b = (cost*posterior[None,:,None]).sum(axis=1).min(axis=1)
        o = cost.min(axis=2) @ posterior
        base, full = np.average(b,weights=weights),np.average(o,weights=weights)
        value = b-o
        target = base-benchmark
        threshold = None if full > benchmark+EPS else max(0., float(target/(base-full)) if base-full > EPS else 0.)
        c = [{'delta':d,'oracle_floor':float(base*(1-d)+full*d)} for d in DELTAS]
        # For a symmetric pair of noisy binary laws also evaluate its exact
        # attainable risk to demonstrate why TV alone need not determine value.
        for point in c:
            z = likelihoods('symmetric',point['delta'])*posterior
            by_signal = np.einsum('sg,pga->psa',z,cost)
            point['symmetric_oracle']=float(np.average(by_signal.min(axis=2).sum(axis=1),weights=weights))
        out[name]={'best_common':float(base),'perfect_gate':float(full),'benchmark':benchmark,
                   'threshold_common_cap':threshold,'threshold_mean_conditional_tv':concentrated(value,weights,target),
                   'pair_gap_range':[float(value.min()),float(value.max())],'curve':c}
    return out


def main():
    train, hf = load('fit',18)
    test, ht = load('test',60)
    jobs = {}
    for signed, cargo_one in [(True,.5),(True,.875),(False,.875)]:
        arr,fit,terminal = matrices(train,cargo_one,signed)
        arr,held,_ = matrices(test,cargo_one,signed,terminal)
        name = ('signed' if signed else 'forecast')+'_cargo1_'+str(cargo_one)
        jobs[name] = {'trained_terminal_readout':terminal,'assessment_pooled_costs':held.tolist(),'priors':{}}
        for prior in [.1,.25,.5,.75,.9]:
            channels = {kind:solve_policy(fit,held,prior,kind) for kind in CHANNELS}
            benchmark = channels['flagged']['curve'][0]['side_enabled']
            if signed:
                channels['paired_oracle'] = oracle(arr,prior,cargo_one,benchmark)
            jobs[name]['priors'][str(prior)] = channels
    key = jobs['signed_cargo1_0.5']['priors']['0.5']
    assert abs(key['flagged']['curve'][0]['masked_minus_original_side']-7.828)<1e-7
    assert abs(key['paired_oracle']['six']['best_common']-54.06433333336)<1e-6
    d = {'design_sha256':hashlib.sha256((HERE/'DESIGN.md').read_bytes()).hexdigest(),
         'inputs_sha256':{'fit_records.json':hf,'test_records.json':ht},'paths':PATHS,
         'conditional_zero_mismatch_upper95_equal_height_sampling':1-.05**(1/60),
         'conditional_zero_mismatch_simultaneous_upper95_each_height':1-(.05/3)**(1/20),'jobs':jobs}
    out=HERE/'results.json'
    out.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
