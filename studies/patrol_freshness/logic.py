"""Policies receive time-indexed purchased receipts; simulator intervention fields are absent."""
from itertools import product

QUERIES = ('A', 'B', 'any', 'both')
POLICIES = ('keep_old', 'overwrite', 'always_refresh', 'any_change', 'dependency_change',
            'selective', 'enumerated', 'defer')
UNKNOWN = -1


def report(bits, query):
    """Three-valued partial evaluation; zero and one are physical gauge readings."""
    if query in ('A', 'B'):
        return bits['AB'.index(query)]
    if query == 'any':
        return 1 if 1 in bits else 0 if tuple(bits) == (0, 0) else UNKNOWN
    if query == 'both':
        return 0 if 0 in bits else 1 if tuple(bits) == (1, 1) else UNKNOWN
    raise ValueError(query)


def possible(old, touched):
    return list(product(*[(a,) if f == 0 and a != UNKNOWN else (0, 1)
                          for a, f in zip(old, touched)]))


def latest(old, touched, new=(-1,-1)):
    return tuple(a if b == UNKNOWN and f == 0 else b for a, f, b in zip(old,touched,new))


def nominal_needs(q):
    return ('AB'.index(q),) if q in ('A', 'B') else (0,1)


def decide(policy, q, old, flags):
    live = latest(old,flags)
    if policy in ('keep_old','defer'):
        return False
    if policy in ('overwrite','always_refresh'):
        return True
    if policy == 'any_change':
        return any(f != 0 for f in flags) or report(old,q) == UNKNOWN
    if policy == 'dependency_change':
        return any(live[i] == UNKNOWN for i in nominal_needs(q))
    if policy == 'selective':
        return report(live,q) == UNKNOWN
    if policy == 'enumerated':
        return len({report(w,q) for w in possible(old,flags)}) != 1
    raise ValueError(policy)


def answer(policy, q, old, flags, new):
    history = report(old,q)
    if policy == 'keep_old':
        return history,history
    now = report(latest(old,flags,new),q)
    if policy == 'overwrite':
        return now,now
    return history,now
