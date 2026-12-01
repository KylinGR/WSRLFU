"""Value of removing specific pre-/post-view archive permissions in a Go2 task."""
from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sequence_policy_audit'))
from evaluate import Branches, CONDITIONS, INDEX, POINTS, SequenceGame

# Order within each permission: lower-early, lower-late, upper-early, upper-late.
PERMISSIONS = {
    'both': (1, 1, 1, 1),
    'no_upper': (1, 1, 0, 0),
    'no_lower': (0, 0, 1, 1),
    'neither': (0, 0, 0, 0),
    'both_late_only': (0, 1, 0, 1),
    'both_early_only': (1, 0, 1, 0),
    'upper_late_only': (1, 1, 0, 1),
    'lower_late_only': (0, 1, 1, 1),
}
NOMINAL = POINTS.index((.15, .15))
TOL = 1e-7


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, sort_keys=True, indent=2) + '\n')


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def allowed(game, permission):
    permissions = PERMISSIONS[permission]
    mask = np.ones(len(game.columns), dtype=bool)
    for _, columns, _, side, _, _, _ in game.info:
        for source in (0, 1):
            col = columns.get('read' + str(source))
            if col is not None:
                mask[col] = bool(permissions[2*source + int(side is not None)])
    return mask


def save_vector(game, x):
    return {'/'.join(k): float(p) for k, p in zip(game.columns, x) if p > 1e-12}


def load_vector(game, data, mask):
    x = np.array([data.get('/'.join(k), 0.) for k in game.columns])
    assert np.max(np.abs(game.A @ x - game.b)) < TOL
    assert np.max(np.abs(x[~mask]), initial=0.) < TOL
    return x


def best_response(game, c, mask):
    # Each outgoing action's objective already includes the probability of external
    # observations. Child information sets add to their parent action's value.
    score = c.copy()
    for row in range(game.A.shape[0]-1, -1, -1):
        constraint = game.A.getrow(row)
        children = constraint.indices[constraint.data == 1]
        parents = constraint.indices[constraint.data == -1]
        value = np.min(score[children[mask[children]]])
        if len(parents) == 1:
            score[parents[0]] += value
        else:
            assert row == 0 and not len(parents)
    return float(value)


def known_policy(game, mask, shift):
    cost = game.total[shift, INDEX['loss']]
    sol = linprog(cost, A_eq=game.A, b_eq=game.b, bounds=np.c_[np.zeros(len(mask)), mask], method='highs')
    assert sol.success, sol.message
    assert abs(sol.fun-best_response(game, cost, mask)) < TOL
    return float(sol.fun), sol.x


def hidden_policy(game, mask, oracle):
    C = game.total[:4, INDEX['loss']]
    eq = hstack((game.A, csr_matrix((len(game.b), 1))), format='csr')
    ub = hstack((csr_matrix(C), -np.ones((4, 1))), format='csr')
    sol = linprog(np.r_[np.zeros(len(mask)), 1.], A_eq=eq, b_eq=game.b, A_ub=ub, b_ub=oracle,
                  bounds=[(0., float(m)) for m in mask]+[(None, None)], method='highs')
    assert sol.success, sol.message
    q = -sol.ineqlin.marginals
    x = sol.x[:-1]
    lower = best_response(game, q @ C, mask) - q @ oracle
    upper = np.max(C @ x - oracle)
    assert abs(sum(q)-1.) < TOL and min(q) >= -TOL
    assert abs(upper-lower) < TOL and abs(upper-sol.fun) < TOL
    return {'regret': float(upper), 'verified_lower': float(lower),
            'adversary': q.tolist(), 'corner_excess': (C @ x - oracle).tolist()}, x


def fit():
    branches = Branches('fit')
    old = json.loads((HERE.parent / 'sequence_policy_audit' / 'fit.json').read_bytes())
    results, frozen = {}, {}
    for service, fee in CONDITIONS:
        k = f'{service}/{fee}'
        game = SequenceGame(branches, service, fee)
        refs = [known_policy(game, allowed(game, 'both'), j) for j in range(len(POINTS))]
        oracle = np.array([v for v, _ in refs[:4]])
        sets = {}
        policies = {'reference': [save_vector(game, x) for _, x in refs], 'hidden': {}, 'nominal': {}}
        for name in PERMISSIONS:
            mask = allowed(game, name)
            result, x = hidden_policy(game, mask, oracle)
            sets[name] = result
            policies['hidden'][name] = save_vector(game, x)
            if k == 'late12/8':
                v, xn = known_policy(game, mask, NOMINAL)
                sets[name]['known_nominal_loss'] = v
                sets[name]['known_nominal_penalty'] = v - refs[NOMINAL][0]
                policies['nominal'][name] = save_vector(game, xn)
        for name, row in sets.items():
            row['restriction_penalty'] = row['regret'] - sets['both']['regret']
            for parent, sup in PERMISSIONS.items():
                if all(a <= b for a,b in zip(PERMISSIONS[name], sup)):
                    assert row['regret'] + TOL >= sets[parent]['regret']
        assert abs(sets['both']['regret']-old['conditions'][k]['generic_lp']['*']['maximum_regret']) < TOL
        results[k] = {'permissions': sets, 'known_full_losses': [v for v, _ in refs]}
        frozen[k] = policies
    write('frozen_policies.json', frozen)
    write('fit.json', {'conditions': results, 'policy_sha256': digest('frozen_policies.json'),
                       'registered_protocol_sha256': digest('PROTOCOL.md'), 'fit_layouts': len(branches.layouts),
                       'fit_branches': len(branches.branches), 'shifts': POINTS})


def score():
    fit_data = read('fit.json')
    assert digest('PROTOCOL.md') == fit_data['registered_protocol_sha256']
    assert digest('frozen_policies.json') == fit_data['policy_sha256']
    frozen = read('frozen_policies.json')
    branches = Branches('test')
    results = {}
    for service, fee in CONDITIONS:
        k = f'{service}/{fee}'
        game = SequenceGame(branches, service, fee)
        policies = frozen[k]
        full = allowed(game, 'both')
        ref = []
        for j, data in enumerate(policies['reference']):
            x = load_vector(game, data, full)
            ref.append(game.layout_stats[:, j, INDEX['loss']] @ x)
        reference = np.array(ref).T
        sets = {}
        for name in PERMISSIONS:
            mask = allowed(game, name)
            x = load_vector(game, policies['hidden'][name], mask)
            per_layout = game.layout_stats[:, :7, INDEX['loss']] @ x - reference[:, :7]
            curves = per_layout.mean(axis=0)
            values = game.score(x)[:7]
            for m in values:
                assert abs(m['correct'] + m['omitted'] + m['wrong'] - 1.) < TOL
            row = {'maximum_excess': float(max(curves)), 'excess_by_shift': curves.tolist(),
                   'excess_by_layout_shift': per_layout.tolist(), 'metrics': values}
            if name in policies['nominal']:
                xn = load_vector(game, policies['nominal'][name], mask)
                nominal = game.layout_stats[:, NOMINAL, INDEX['loss']] @ xn - reference[:, NOMINAL]
                row.update(known_nominal=game.score(xn)[NOMINAL], known_nominal_penalty=float(np.mean(nominal)),
                           known_nominal_penalty_by_layout=nominal.tolist())
            sets[name] = row
        for name, row in sets.items():
            row['difference_from_full_maximum'] = row['maximum_excess'] - sets['both']['maximum_excess']
        results[k] = {'permissions': sets, 'model_informed_full_reference': reference.mean(axis=0).tolist()}
        for name, row in sets.items():
            training = fit_data['conditions'][k]['permissions'][name]
            print(k, name, f"fit+{training['restriction_penalty']:.4f}", f"panel+{row['difference_from_full_maximum']:.4f}",
                  (f"nominal train+{training['known_nominal_penalty']:.4f}, test+{row['known_nominal_penalty']:.4f}"
                   if 'known_nominal_penalty' in row else ''))
    write('results.json', {'conditions': results, 'scored_policy_sha256': digest('frozen_policies.json'),
                           'evaluation_layouts': len(branches.layouts), 'evaluation_branches': len(branches.branches),
                           'shifts': POINTS[:7], 'nominal': POINTS[NOMINAL]})


if __name__ == '__main__':
    {'fit': fit, 'test': score}[sys.argv[1]]()
