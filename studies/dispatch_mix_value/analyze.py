"""Price knowing the work order before the first movement on recorded, fully crossed action trees."""
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
DIRECT = ("pass", "wait", "descend")
ROOTS = DIRECT + ("side",)
ORDERS = ("forecast", "signed")

def read(name):
    return json.loads((HERE.parent / name).read_text())

def symbols(row):
    return row["path"], row["side"] if row["path"].startswith("s_") else -2, row["obs"]

def penalty(row, label, order):
    if label == -1 or not row["ok"]:
        return 90.0
    supported = row["source"] and row["obs"] == label
    return 180.0 * (label != row["c"] or (order == "signed" and not supported))

def distribution(rows, prior):
    out = []
    for row in rows:
        probability = prior if row["c"] else 1-prior
        out.append((row, probability))
    return out

def fit(rows, order):
    sums = defaultdict(lambda: np.zeros(3))
    # All three reports are explicit choices, including omission.
    for row, weight in rows:
        sums[symbols(row)] += weight*np.array([penalty(row, y, order) for y in (-1,0,1)])
    reports = {key:int(np.argmin(value))-1 for key,value in sums.items()}
    choices = {path: [(path, path)] for path in DIRECT}
    choices["side"] = list(product(("s_pass","s_wait","s_descend"), repeat=2))
    policies = {}
    for root, options in choices.items():
        candidates = [(score(rows, order, (option,reports)),option) for option in options]
        policies[root] = (min(candidates, key=lambda x:x[0])[1], reports)
    return policies

def score(rows, order, policy):
    routes, reports = policy
    total = mass = 0.0
    for row, weight in rows:
        side = row["side"] if row["path"].startswith("s_") else 0
        if row["path"] != routes[side]:
            continue
        report = reports.get(symbols(row), -1)
        total += weight*(row["time"]+penalty(row,report,order))
        mass += weight
    return total/mass

def lower_envelope(train_cost):
    forecast, signed = (train_cost[k] for k in ORDERS)
    cuts = [0.,1.]
    for left,right in combinations(ROOTS,2):
        a = forecast[left]-forecast[right]
        b = signed[left]-signed[right]
        if a != b and 0 < a/(a-b) < 1:
            cuts.append(a/(a-b))
    intervals = []
    for lo,hi in zip(sorted(cuts),sorted(cuts)[1:]):
        if hi-lo < 1.e-10:
            continue
        p = (lo+hi)/2
        winner=min(ROOTS,key=lambda r:(1-p)*forecast[r]+p*signed[r])
        if intervals and intervals[-1][2]==winner:
            intervals[-1][1]=hi
        else:
            intervals.append([lo,hi,winner])
    return intervals

def main():
    fit_rows = read('rgb_alias_option/fit_records.json')
    test_rows = read('live_contract_choice/test_records.json')
    assert len(set(r['i'] for r in test_rows))==36 and len(test_rows)==864
    assert len(set(r['i'] for r in fit_rows))==18 and len(fit_rows)==432
    for dataset in (fit_rows,test_rows):
        assert {r['front'] for r in dataset}=={0}
    out={}
    for prior in (.50,.55,.60,.65,.70,.75,.80,.85,.875,.90,.95,.99):
        train=distribution(fit_rows,prior); test=distribution(test_rows,prior)
        pol={order:fit(train,order) for order in ORDERS}
        train_cost={o:{r:score(train,o,pol[o][r]) for r in ROOTS} for o in ORDERS}
        test_cost={o:{r:score(test,o,pol[o][r]) for r in ROOTS} for o in ORDERS}
        separate={o:min(ROOTS,key=lambda r:train_cost[o][r]) for o in ORDERS}
        intervals=lower_envelope(train_cost)
        points={}
        for fraction in (0.,.025,.05,.10,.25,.5,.75,.90,.95,1.):
            root=min(ROOTS,key=lambda r:(1-fraction)*train_cost['forecast'][r]+fraction*train_cost['signed'][r])
            diff=sum(q*(test_cost[o][root]-test_cost[o][separate[o]]) for o,q in zip(ORDERS,(1-fraction,fraction)))
            points[str(fraction)]={'root':root,'heldout_loss_saved_if_order_known':diff}
        out[str(prior)]={'fit_cost':train_cost,'test_cost':test_cost,'separate_roots':separate,'common_first_fit_intervals_signed_fraction':intervals,'test_by_signed_fraction':points}
    frozen=read('live_contract_choice/independent.json')['primary_mean']
    assert abs(out['0.875']['test_by_signed_fraction']['0.5']['heldout_loss_saved_if_order_known']-frozen)<1.e-7
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for p,r in out.items(): print(p,r['separate_roots'],r['common_first_fit_intervals_signed_fraction'],round(r['test_by_signed_fraction']['0.5']['heldout_loss_saved_if_order_known'],3))
if __name__=='__main__':
    main()
