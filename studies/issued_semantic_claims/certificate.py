"""A finite-batch bound for the error fraction among the reports that will actually be issued."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom

@lru_cache(maxsize=None)
def bound(n, x, n_cal, n_test, eta):
    if not (0 <= x <= n <= n_cal and 0 < eta < 1):
        raise ValueError("Invalid audit counts or tail probability")
    candidate = np.arange(n_test + 1)
    possible = candidate[hypergeom.sf(n - 1, n_cal + n_test, n + candidate, n_cal) > eta]
    if not len(possible):
        raise ArithmeticError("No compatible issue total")
    positive = possible[possible > 0]
    if not len(positive):
        return dict(min_issued=int(possible.min()), max_error_fraction=0., worst_t=0, worst_u=0)
    lo = np.zeros_like(positive)
    hi = positive.copy()
    while np.any(hi > lo):
        mid = (lo + hi + 1) // 2
        allowed = hypergeom.cdf(x, n + positive, x + mid, n) > eta
        lo = np.where(allowed, mid, lo)
        hi = np.where(allowed, hi, mid - 1)
    i = int(np.argmax(lo / positive))
    return dict(min_issued=int(possible.min()), max_error_fraction=float(lo[i]/positive[i]),
                worst_t=int(positive[i]), worst_u=int(lo[i]))
