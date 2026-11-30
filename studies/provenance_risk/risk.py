"""Finite threshold-grid group scores. The last level must always abstain."""
from fractions import Fraction
from math import ceil

def group_entrance(unsafe_by_level):
    """Index at which this group's entire remaining suffix is safe."""
    if not unsafe_by_level or unsafe_by_level[-1]:
        raise ValueError('Missing final always-safe abstention level')
    return 1+max((j for j,bad in enumerate(unsafe_by_level) if bad),default=-1)

def cut_level(group_scores,alpha,last_level):
    """Split-conformal cutoff, including the deterministic safe option for small samples."""
    a=Fraction(str(alpha))
    scores=sorted(group_scores)
    if not 0<a<1 or any(not isinstance(s,int) or not 0<=s<=last_level for s in scores):
        raise ValueError('Invalid risk level or nonconformity')
    k=ceil((len(scores)+1)*(1-a))
    return scores[k-1] if k<=len(scores) else last_level

def events(issued_claims,raw_violations=()):
    """Map one history/query/threshold to truth, licensed-proof, and raw-joint audit flags.

    truth_ok and proof_ok must be True, False, or None; an emitted indeterminate claim fails
    conservatively. Omitting a claim means abstention. raw_violations should include every
    accepted raw field that is unmatched, contradicted or uncheckable and not just cited fields.
    The third flag uses the joint event, so it includes failures of entailment or provenance.
    """
    claims=list(issued_claims)
    for c in claims:
        if not all(c[k] is True or c[k] is False or c[k] is None for k in ('truth_ok','proof_ok')):
            raise ValueError('Unknown gold status must be explicit None')
    truth=any(c['truth_ok'] is not True for c in claims)
    lic=truth or any(c['proof_ok'] is not True for c in claims)
    raw=lic or any(raw_violations)
    return truth,lic,raw

def group_events(level_histories):
    """level_histories[j] is a complete iterable of three-flag audit records."""
    table=[]
    for level in level_histories:
        rec=list(level)
        if not rec: raise ValueError('An empty recorded level cannot establish complete coverage')
        if any(len(e)!=3 for e in rec): raise ValueError('Each event needs three audit flags')
        table.append(tuple(any(e[t] for e in rec) for t in range(3)))
    return [group_entrance([row[t] for row in table]) for t in range(3)]
