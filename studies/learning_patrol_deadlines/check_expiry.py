"""Check declared forgetting ages with the independently implemented scalar posterior controller."""
import argparse
from pathlib import Path

from records import Bank, load, dump
from online import model_from
from expiry import policies


def check(native, regression, destination, horizon=128):
    tested = 0
    max_preservation_error = 0.
    cutoffs = {}
    for split, rows in load(regression).items():
        data = Bank(native, split).averages()
        cutoffs[split] = []
        for hazard, record in rows.items():
            model = model_from(data, float(hazard))
            table, _ = policies(model, horizon)
            expiry = record['first_certified_age']
            sample = {1, 2, 4, 8, 16, 40, 80, 120, min(expiry, 127), max(1, expiry - 1)}
            for age in sample:
                remaining_cases = {1, min(3, horizon-age), min(8, horizon-age)}
                for remaining in remaining_cases:
                    for lead in range(len(model.active)):
                        for state in (-age, 0, age):
                            q = model.actions(lead, state, remaining)
                            expected = q[1] < q[0] - 1e-9
                            index = horizon + state if state > 0 else -state
                            assert table[remaining - 1, index, lead] == expected
                            tested += 1
            if expiry > 1:
                age = expiry - 1
                prefix = table[:horizon - age]
                assert (prefix[:, [age, horizon + age], :] != prefix[:, [0], :]).any()
            max_preservation_error = max(max_preservation_error, abs(record['forced_erasure_excess'][str(expiry)]))
            cutoffs[split].append((float(hazard), expiry))
            model.actions.cache_clear()
            model.future.cache_clear()
    dump(destination, dict(scalar_issued_actions_rebuilt=tested, matched_age_boundaries=cutoffs,
                           max_abs_per_job_loss_change_after_certified_erasure=max_preservation_error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('expiry_results', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    check(args.native, args.expiry_results, args.out)
