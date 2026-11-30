"""Independent exhaustive walk search, followed by direct all-level citation selection."""
import numpy as np


def walked_masks(budget):
    found = {}
    stack = [(0, 1, 0)]
    while stack:
        vertex, mask, spent = stack.pop()
        if vertex == 1:
            found[mask] = min(spent, found.get(mask, 1000))
        if spent < budget:
            for nxt in range(3):
                if abs(vertex - nxt) == 1:
                    stack.append((nxt, mask | (1 << nxt), spent + 1))
    return found


def exhaustive(signs, grades, request, ranks):
    """Every integer level is checked directly, without eligibility-change bins."""
    levels = np.arange(1001)[:, None]
    realized = np.zeros((1001, 3), dtype=bool)
    shortest = np.full((1001, 3), 100, dtype=np.uint8)
    by_mask = {}
    for mask, cost in walked_masks(3).items():
        ids = [i for i in range(3) if mask & (1 << i)]
        choices = np.array([ranks[tuple(ids)][i] for i in ids], dtype=float)
        eligible = (np.array(signs)[ids] == request) & (np.array(grades)[ids] >= levels)
        winners = np.where(eligible, choices, -np.inf).argmax(axis=1)
        winner = np.where(eligible.any(axis=1), np.array(ids)[winners], -1)
        by_mask[mask] = winner
        active = np.flatnonzero(winner >= 0)
        realized[active, winner[active]] = True
        shortest[active, winner[active]] = np.minimum(shortest[active, winner[active]], cost)
    assert walked_masks(1) == {3: 1} and walked_masks(3) == {3: 1, 7: 3}
    return realized, shortest, by_mask
