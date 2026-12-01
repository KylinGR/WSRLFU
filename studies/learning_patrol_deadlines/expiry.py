"""Certify when the most recent actually paid service observation can be erased at a fixed hazard."""
import argparse
from pathlib import Path
import numpy as np

from records import Bank, dump, load
from online import model_from
from receipt_age import HAZARDS


def policies(model, horizon):
    ages = np.arange(1, horizon + 1)
    distance = .5 * (1 - 2 * model.hazard) ** ages
    long_probability = np.r_[.5, .5 - distance, .5 + distance]
    increment = np.r_[0, np.minimum(ages + 1, horizon), horizon + np.minimum(ages + 1, horizon)]
    immediate = ((1 - long_probability[:, None, None]) * model.c[None, :, 0, :] +
                 long_probability[:, None, None] * model.c[None, :, 1, :])
    table = np.empty((horizon, len(increment), len(model.active)), dtype=bool)
    future = np.zeros(len(increment))
    for remaining in range(horizon):
        missing = future[increment]
        measured = (1 - long_probability) * future[1] + long_probability * future[1 + horizon]
        early = immediate[:, :, 0] + missing[:, None]
        late = (immediate[:, :, 1] + missing[:, None] +
                (measured - missing)[:, None] * model.active[None, :])
        table[remaining] = late < early - 1.e-9
        future = np.where(table[remaining], late, early).mean(axis=1)
    return table, future[0] / horizon


def certificate(table):
    horizon = len(table)
    different = []
    for age in range(1, horizon):
        # On the first job there is no previous receipt. At age k, at most H-k jobs remain.
        prefix = table[:horizon - age]
        mismatch = prefix[:, [age, horizon + age], :] != prefix[:, [0], :]
        if mismatch.any():
            different.append(age)
    return 1 + max(different, default=0)


def forward(model, table, expires_at):
    horizon = len(table)
    positions = len(table[0])
    age = np.r_[0, np.arange(1, horizon + 1), np.arange(1, horizon + 1)]
    increment = np.where((age == 0) | (age >= expires_at - 1), 0, np.arange(positions) + 1)
    increment = np.minimum(increment, positions - 1)
    after_receipt = (1, 1 + horizon) if expires_at > 1 else (0, 0)
    mass = np.zeros((positions, 2))
    mass[0] = .5
    total = 0.
    for remaining in range(horizon - 1, -1, -1):
        late = table[remaining]
        paid = (late * model.active).mean(axis=1)
        following = np.zeros_like(mass)
        for clock in (0, 1):
            amount = mass[:, clock]
            expected = np.where(late, model.c[:, clock, 1], model.c[:, clock, 0]).mean(axis=1)
            total += amount @ expected
            np.add.at(following[:, clock], increment, amount * (1 - paid))
            following[after_receipt[clock], clock] += amount @ paid
        mass = (1 - model.hazard) * following + model.hazard * following[:, ::-1]
        assert abs(mass.sum() - 1) < 1e-11
    return float(total / horizon)


def run(native, age_values, destination, horizon=128):
    reference = load(age_values)
    results = {}
    for name in ('test', 'offgrid'):
        physics = Bank(native, name).averages()
        rows = {}
        for hazard in HAZARDS:
            model = model_from(physics, hazard)
            table, optimal = policies(model, horizon)
            expiry = certificate(table)
            costs = {str(k): forward(model, table, k) for k in {1, 4, 8, expiry, horizon + 1}}
            age_result = reference[name]
            prior = age_result['no_memory_value']
            saved = age_result['prices'][str(hazard)]['value_by_horizon'][str(horizon)]
            assert abs(optimal - (prior - saved)) < 2e-9
            informed_mean = model.c.mean(axis=1)
            fixed_late = informed_mean[:, 1] < informed_mean[:, 0] - 1.e-9
            fixed_table = np.broadcast_to(fixed_late, table.shape)
            recalibrated = forward(model, fixed_table, 1)
            assert abs(recalibrated - prior) < 2e-9
            assert abs(costs[str(expiry)] - optimal) < 2e-9
            assert abs(costs[str(horizon + 1)] - optimal) < 2e-9
            assert min(costs.values()) >= optimal - 2e-9
            rows[str(hazard)] = dict(first_certified_age=expiry, unrestricted_loss=optimal,
                forced_erasure_excess={key: value - optimal for key, value in costs.items()},
                immediate_erasure_under_original_policy=costs['1'], optimized_without_memory=recalibrated)
        results[name] = rows
    dump(destination, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('receipt_age_results', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.native, args.receipt_age_results, args.out)
