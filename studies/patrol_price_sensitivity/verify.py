"""Audit the published price sweep against terminal-path accounting and fresh optimization."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack, vstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sequence_policy_audit'))
from evaluate import Branches, POINTS, SequenceGame

EPS = 1e-7
METHODS = ('both', 'both_early_only', 'both_late_only', 'deterministic')
SHIFTS = np.array(POINTS[:7])
PRICES = tuple(product((0., .15), (0, 8, 16), (45, 90, 180), (90, 180, 360)))
MOTORS = ('pass', 'descend', 'wait')
# Costs are all attached to completed route realizations and signed leaves.
TIME, READ, OPEN, BAD = range(4)


def key(service, noise, fee, omission, wrong):
    return f'{service}/{noise:.2f}/{fee}/{omission}/{wrong}'


def read(name):
    return json.loads((HERE / name).read_bytes())


class TerminalAudit:
    def __init__(self, split, service):
        native = Branches(split)
        self.tree = SequenceGame(native, service, 0)  # previous release's action alphabet and flow
        labels = self.tree.columns
        self.paths = {path: i for i, path in enumerate(labels)}
        self.names = tuple('/'.join(path) for path in labels)
        self.masks = {}
        for method in METHODS:
            mask = np.ones(len(labels), dtype=bool)
            for j, path in enumerate(labels):
                if path[-1] in ('read0', 'read1'):
                    after = any(token.startswith('side=') for token in path[:-1])
                    mask[j] = not ((after and method == 'both_early_only') or
                                   (not after and method == 'both_late_only'))
            self.masks[method] = mask
        # Two endpoint tensors for never/always flipping a returned class. Coefficients
        # for any registered probability are their linear interpolation.
        self.basis = np.zeros((2, len(SHIFTS), 4, len(labels)))
        locs = range(len(native.layouts))
        assert list(locs) == native.layouts
        for j, path in enumerate(labels):
            route = path[-1]
            if route not in MOTORS:
                continue
            history = path[:-1]
            side, required, post_reads = None, {}, 0
            for item in history:
                kind, symbol = item.split('=')
                if kind == 'side':
                    side = int(symbol)
                else:
                    src = int(kind[-1])
                    assert src not in required and kind in ('read0', 'read1')
                    required[src] = int(symbol)
                    post_reads += int(side is not None)
            delay = (12 if service == 'late12' else 0) * post_reads
            for layout, wing, h0, h1 in product(locs, (0, 1), (0, 1), (0, 1)):
                past = (h0, h1)
                if any(past[i] != bit for i, bit in required.items()):
                    continue
                row = native.branches[layout, wing, side is not None, 0, delay, route]
                if row['side'] != side:
                    continue
                reach = 1. / (8 * len(locs))
                self.basis[:, :, TIME, j] += reach * row['elapsed']
                self.basis[:, :, READ, j] += reach * len(required)
                self.basis[:, :, OPEN, j] += reach
                if not row['served'] or row['source'] < 0:
                    continue
                lookup = {(item['cargo'], item['open']): item for item in row['receipt']}
                # Both independently perturbed shutters are summed explicitly, including
                # the unvisited shutter. Every admissible return has two possible reports.
                for c0, c1 in product((0, 1), repeat=2):
                    now = (c0, c1)
                    state_weight = np.where(np.equal(now, past), 1. - SHIFTS, SHIFTS).prod(axis=1)
                    weight = reach * .5 * state_weight
                    for cargo in (0, 1):
                        photo = lookup[cargo, now[row['source']]]
                        if photo['y'] < 0:
                            continue
                        for flip in (0, 1):
                            received = int(photo['y']) ^ flip
                            col = self.paths[path + (f'label={received}', 'emit')]
                            self.basis[flip, :, OPEN, col] -= weight
                            if received != cargo or not photo['eligible']:
                                self.basis[flip, :, BAD, col] += weight

    def prices(self, noise, fee, omission, wrong):
        weight = np.array([1., fee, omission, wrong])
        coefs = (1 - noise) * self.basis[0] + noise * self.basis[1]
        return np.einsum('sfc,f->sc', coefs, weight)

    def vector(self, sparse, method):
        vector = np.array([sparse.get(label, 0.) for label in self.names])
        assert set(sparse) <= set(self.names)
        assert min(vector) >= -EPS and max(vector) <= 1 + EPS
        assert np.max(np.abs(self.tree.A @ vector - self.tree.b)) < EPS
        assert not np.any(vector[~self.masks[method]] > EPS)
        if method == 'deterministic':
            assert np.max(np.abs(vector - np.round(vector))) < EPS
        return vector

    def best(self, costs, method):
        row = costs.copy()
        row[~self.masks[method]] = np.inf
        # Every observation-contingent information set adds its minimal continuation
        # to the parent. Conditional reach is already in the original leaf coefficients.
        for constraints in reversed(self.tree.flow):
            next_cost = min(row[j] for j, coefficient in constraints.items() if coefficient == 1)
            parent = [j for j, coefficient in constraints.items() if coefficient == -1]
            if parent:
                row[parent[0]] += next_cost
        return float(next_cost)

    def verify_optimum(self, costs, informed, method):
        corners = costs[:4]
        tree = self.tree
        n = len(self.names)
        constraint = hstack((csr_matrix(corners), -np.ones((4, 1))), format='csr')
        flow = hstack((tree.A, csr_matrix((len(tree.b), 1))), format='csr')
        upper = np.r_[self.masks[method].astype(float), np.inf]
        lower = np.r_[np.zeros(n), -np.inf]
        c = np.r_[np.zeros(n), 1.]
        if method == 'deterministic':
            feasible = LinearConstraint(vstack((flow, constraint)),
                                        np.r_[tree.b, [-np.inf] * 4], np.r_[tree.b, informed[:4]])
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
                ans = milp(c, integrality=np.r_[np.ones(n, dtype=int), 0],
                           bounds=Bounds(lower, upper), constraints=feasible,
                           options={'mip_rel_gap': 0., 'mip_abs_gap': 1e-10,
                                    'mip_feasibility_tolerance': 1e-9})
            assert ans.success and ans.mip_gap < EPS
            pure = np.round(ans.x[:-1])
            assert np.array_equal(tree.A @ pure, tree.b)
            independent_lower = ans.mip_dual_bound
            assert abs(max(corners @ pure - informed[:4]) - independent_lower) < EPS
        else:
            ans = linprog(c, A_eq=flow, b_eq=tree.b, A_ub=constraint, b_ub=informed[:4],
                          bounds=list(zip(lower, upper)), method='highs',
                          options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
            assert ans.success
            adversary = -ans.ineqlin.marginals
            assert abs(adversary.sum() - 1) < EPS and min(adversary) > -EPS
            independent_lower = self.best(adversary @ corners, method) - adversary @ informed[:4]
        assert abs(ans.fun - independent_lower) < EPS
        return ans.fun, independent_lower


def counts(vals):
    return {'positive': sum(float(v) > EPS for v in vals), 'tie': sum(abs(float(v)) <= EPS for v in vals),
            'negative': sum(float(v) < -EPS for v in vals), 'minimum': min(vals), 'maximum': max(vals)}


def reversals(rows, field):
    bins = Counter()
    examples = {}
    details = []
    for q, f, m, w in PRICES:
        fast = rows[key('free-clock', q, f, m, w)][field]
        slow = rows[key('late12', q, f, m, w)][field]
        a = fast['both_early_only'] - fast['both_late_only']
        b = slow['both_late_only'] - slow['both_early_only']
        if min(a, b) > EPS:
            label = 'strict'
        elif min(a, b) < -EPS:
            label = 'opposite_in_one_or_both'
        elif max(a, b) <= EPS:
            label = 'both_tied'
        else:
            label = 'one_strict_one_tied'
        bins[label] += 1
        row = {'noise': q, 'fee': f, 'omission': m, 'wrong': w, 'late_access_advantage_fast': a,
               'early_access_advantage_slow': b, 'category': label}
        examples.setdefault(label, row)
        details.append(row)
    return {'pairings': 54, 'counts': dict(bins), 'first_examples': examples, 'pairs': details}


def main():
    frozen = read('frozen.json')
    reported = read('results.json')
    assert sha256((HERE / 'frozen.json').read_bytes()).hexdigest() == reported['policy_sha256']
    assert sha256((HERE / 'PROTOCOL.md').read_bytes()).hexdigest() == frozen['protocol']
    assert len(reported['games']) == len(frozen['games']) == 108
    errors = Counter()
    checks = Counter()
    def compare(a, b, name):
        n = np.asarray(a) - np.asarray(b)
        err = float(np.max(np.abs(n)))
        errors[name] = max(errors[name], err)
        checks[name] += int(n.size)
        if err >= EPS:
            raise ValueError((name, err))
    rows = {}
    noisy_primary = {}
    for service in ('free-clock', 'late12'):
        train = TerminalAudit('fit', service)
        test = TerminalAudit('test', service)
        assert train.names == test.names
        for noise, fee, omission, wrong in PRICES:
            k = key(service, noise, fee, omission, wrong)
            arm = frozen['games'][k]
            cfit = train.prices(noise, fee, omission, wrong)
            ctest = test.prices(noise, fee, omission, wrong)
            informed = np.array([train.best(c, 'both') for c in cfit])
            reference = np.array([train.vector(x, 'both') for x in arm['reference']])
            compare(np.einsum('sc,sc->s', cfit, reference), informed, 'informed_fitted_root_values')
            outside = np.einsum('sc,sc->s', ctest, reference)
            outf, outt = {}, {}
            for method in METHODS:
                strategy = arm['methods'][method]
                v = train.vector(strategy['policy'], method)
                new_fit = max((cfit @ v - informed)[:4])
                fitted, lower = train.verify_optimum(cfit, informed, method)
                compare([new_fit, lower, fitted], [strategy['fit'], strategy['bound'], strategy['fit']],
                        'integer_optima' if method == 'deterministic' else 'mixed_optima')
                if (method, noise, fee, omission, wrong) == ('both', .15, 8, 90, 180):
                    emitted = (1-noise)*test.basis[0] + noise*test.basis[1]
                    abs_cost = ctest @ v
                    p_pass = v[test.paths[('pass',)]]
                    omit = emitted[:, OPEN] @ v
                    assert p_pass == 1 and np.max(np.abs(omit - 1.)) < EPS
                    noisy_primary[service] = {'pass_at_dispatch_probability': float(p_pass),
                                               'heldout_omission_rates': omit.tolist(),
                                               'heldout_absolute_losses': abs_cost.tolist()}
                shifts = ctest @ v - outside
                recorded = reported['games'][k][method]
                compare(shifts, recorded['shifts'], 'heldout_shift_excesses')
                compare(max(shifts), recorded['peak'], 'heldout_maxima')
                outf[method], outt[method] = float(new_fit), float(max(shifts))
            rows[k] = {'fit': outf, 'test': outt, 'fee': fee, 'noise': noise, 'omission': omission, 'wrong': wrong,
                       'schedule': service, 'fit_gain': outf['deterministic']-outf['both'],
                       'test_gain': outt['deterministic']-outt['both']}
        print('verified', service, flush=True)
    assert all(v['fit_gain']>=-EPS for v in rows.values())
    group = {}
    for label in ('all','schedule','fee','noise','omission','wrong'):
        levels = ['all'] if label=='all' else sorted({r[label] for r in rows.values()})
        group[label] = {}
        for lvl in levels:
            subset = [v for v in rows.values() if label=='all' or v[label]==lvl]
            group[label][str(lvl)] = {stage: counts([r[stage+'_gain'] for r in subset]) for stage in ('fit','test')}
    old = json.loads((HERE.parent/'sequence_policy_audit'/'results.json').read_bytes())
    original = rows['late12/0.00/8/90/180']
    old_case = old['conditions']['late12/8']['models']
    compare([original['test']['deterministic'],original['test']['both']],
            [old_case[x]['worst_seven_vs_drift_aware_fit'] for x in ('best_deterministic','generic_randomized')],
            'original_heldout_control')
    result = {'game_count':len(rows), 'new_integer_solves':len(rows), 'new_mixed_solves':3*len(rows),
              'frozen_sha256':reported['policy_sha256'], 'counts':checks, 'maximum_absolute_errors':errors,
              'randomization_gain':group, 'timing_reversal':{s:reversals(rows,s) for s in ('fit','test')},
              'primary_clean':original, 'primary_with_reader_flips':noisy_primary, 'independent_game_results':rows}
    (HERE/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(group['all'], {s:result['timing_reversal'][s]['counts'] for s in ('fit','test')})
if __name__=='__main__':
    main()
