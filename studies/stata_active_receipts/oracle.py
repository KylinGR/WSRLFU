"""Exact certificate reachability under at most one actual packet per four seconds."""
from itertools import product


def certified(state, status):
    if status and 1 in state:
        return True
    return 2 not in state


def attainable(response_rows, status):
    initial = (2, 2, 2, 2)
    reachable = {initial}
    for start in range(0, len(response_rows), 4):
        after = set(reachable)
        for before, row in product(reachable, response_rows[start:start+4]):
            updated = tuple(old if old != 2 else int(new) for old,new in zip(before, row))
            if certified(updated, status):
                return True
            after.add(updated)
        reachable = after
    return False
