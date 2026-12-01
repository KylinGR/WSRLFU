"""Cross-check frozen permissions from literal observation histories and the prior full solver."""
import json
import numpy as np
from run import HERE, PERMISSIONS, digest, read, write


def admissible(permission, history, action):
    if action not in ('read0','read1'):
        return True
    after = any(s.startswith('side=') for s in history)
    if permission == 'both':
        return True
    if permission == 'no_upper':
        return action == 'read0'
    if permission == 'no_lower':
        return action == 'read1'
    if permission == 'neither':
        return False
    if permission == 'both_late_only':
        return after
    if permission == 'both_early_only':
        return not after
    if permission == 'upper_late_only':
        return action == 'read0' or after
    if permission == 'lower_late_only':
        return action == 'read1' or after
    raise KeyError(permission)


def main():
    fit, test, frozen = read('fit.json'), read('results.json'), read('frozen_policies.json')
    assert fit['policy_sha256'] == test['scored_policy_sha256'] == digest('frozen_policies.json')
    assert digest('PROTOCOL.md') == fit['registered_protocol_sha256']
    prior = json.loads((HERE.parent/'implementable_regret'/'heldout.json').read_bytes())['tests']
    numerical = []
    count = 0
    for cond, rr in test['conditions'].items():
        oracle_losses = rr['model_informed_full_reference']
        prior_max = []
        for i, old in enumerate(prior[cond]):
            models = old['methods']
            known = models['delta_aware_train']['means']['loss']
            numerical.append(abs(oracle_losses[i] - known))
            prior_max.append(models['minimax_*']['means']['loss'] - known)
        numerical.append(abs(max(prior_max)-rr['permissions']['both']['maximum_excess']))
        for name in PERMISSIONS:
            row = fit['conditions'][cond]['permissions'][name]
            numerical.append(abs(row['regret']-row['verified_lower']))
            raw = np.asarray(rr['permissions'][name]['excess_by_layout_shift'])
            assert raw.shape == (12,7)
            numerical.append(abs(max(raw.mean(axis=0))-rr['permissions'][name]['maximum_excess']))
            for typ in ('hidden','nominal'):
                if name not in frozen[cond][typ]:
                    continue
                for path, x in frozen[cond][typ][name].items():
                    parts = path.split('/')
                    assert x > 0 and admissible(name, parts[:-1], parts[-1])
                    if cond.startswith('dock-only') and parts[-1] in ('read0','read1'):
                        assert not any(s.startswith('side=') for s in parts)
                    count += 1
    assert max(numerical) < 1e-7
    write('verification.json', {'permission_games':32, 'nominal_permission_games':8,
          'positive_action_realizations_checked':count, 'max_numeric_check_discrepancy':max(numerical),
          'frozen_sha256':digest('frozen_policies.json'), 'test_layouts':12,
          'cross_checks':['per-action permission checked with separately specified literal rule',
                          'training-informed test reference compared with earlier independent two-rate solver at 28 shifts',
                          'earlier unrestricted mixed-control panel maxima compared in four services',
                          'dynamic programming lower bounds compared with all 32 attained LP objectives',
                          'seven-shift maxima recomputed from twelve complete layouts']})
    print(count, max(numerical))


if __name__ == '__main__':
    main()
