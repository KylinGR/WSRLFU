"""Decision sufficiency under shared measurement interpretations and a bounded number of changed records."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RAYS = HERE.parent / 'registered_ray_patrol'
sys.path.insert(0, str(RAYS))
from certificate import distance
from evaluate import TRAIN, category

KS = (4, 8, 16, 32, 64)
KERNELS = ('uniform', 'distance')
GAMMAS = (0, 1, 2, 4)
TOL = 1e-10
MARGINS = range(3)


def feature(station, m):
    return station['prior'][m], station['range'], station['mismatch'], station['agreement'][m]


def historical(rows):
    atoms = sorted(((row['visit'], row['query'], site['station']), site, row['current'])
                   for row in rows if row['visit'] in TRAIN and row['menu'] for site in row['menu'])
    outcome = np.array([[np.nan if site['paid'][m] and not ref[m] else float(bool(site['paid'][m]) and site['paid'][m] == ref[m])
                         for _, site, ref in atoms] for m in MARGINS])
    assert len(atoms) == 204
    return [row[1] for row in atoms], outcome


def estimators(row, atoms):
    distances = np.array([[[distance(feature(site, m), feature(old, m)) for old in atoms]
                           for site in row['menu']] for m in MARGINS])
    ranked = distances.argsort(axis=-1, kind='stable')
    out = {}
    for k in KS:
        for kernel in KERNELS:
            weights = np.zeros_like(distances)
            indices = ranked[:, :, :k]
            selected = np.take_along_axis(distances, indices, axis=-1)
            w = 1 / (1 + selected) if kernel == 'distance' else np.ones_like(selected)
            np.put_along_axis(weights, indices, w / w.sum(axis=-1, keepdims=True), axis=-1)
            out[k, kernel] = weights
    return out


def endpoints(w, returned, gamma):
    """Tight bounds for each model and signed expression. Last axis is a physical source."""
    lower = np.where(np.isnan(returned), np.minimum(0, w), w * returned)
    upper = np.where(np.isnan(returned), np.maximum(0, w), w * returned)
    lo, hi = lower.sum(axis=-1), upper.sum(axis=-1)
    if gamma:
        down = lower - np.minimum(0, w)
        up = np.maximum(0, w) - upper
        n = min(gamma, w.shape[-1])
        lo -= np.partition(down, -n, axis=-1)[..., -n:].sum(axis=-1)
        hi += np.partition(up, -n, axis=-1)[..., -n:].sum(axis=-1)
    return lo, hi


def intervals(weights, records, gamma, mode):
    w = weights[:, 0] - weights[:, 1]
    if mode == 'shared':
        return endpoints(w, records, gamma)
    lo, hi = endpoints(weights, records[:, None, :], gamma)
    ident = np.max(np.abs(w), axis=-1) < TOL
    return np.where(ident, 0, lo[:, 0] - hi[:, 1]), np.where(ident, 0, hi[:, 0] - lo[:, 1])


def decision(lo, hi, tie):
    early = float(lo.min()) >= -TOL
    late = float(hi.max()) <= TOL
    if early and late:
        return tie, True
    if early or late:
        return int(late), True
    return tie, False


def choose(weights, records, gamma, mode, tie):
    return decision(*intervals(weights, records, gamma, mode), tie)


def until_certified(weights, records, gamma, mode, tie, cache):
    relevant = np.max(weights, axis=(0, 1)) > 0
    priority = abs(weights[:, 0] - weights[:, 1]).max(axis=0)
    needed = relevant & ~cache
    order = np.flatnonzero(needed)
    order = order[np.argsort(-priority[order], kind='stable')]
    if mode == 'shared':
        order = order[priority[order] > 0]
    # For this fixed reveal order exact confidence sets are nested. Binary search returns
    # exactly the transcript length obtained by checking after each physical archive read.
    before = np.where(cache, records, np.nan)
    def prefix(length):
        masked = before.copy()
        idx = order[:length]
        masked[:, idx] = records[:, idx]
        return choose(weights, masked, gamma, mode, tie)
    all_ans = prefix(len(order))
    length = len(order)
    if all_ans[1]:
        left, right = 0, length
        while left < right:
            mid = (left + right) // 2
            if prefix(mid)[1]:
                right = mid
            else:
                left = mid + 1
        length = left
    ans = prefix(length)
    cache[order[:length]] = True
    assert ans[1] == all_ans[1]
    return ans, length


def label(k, kernel, breadth):
    return f'k{k}-{kernel}-{breadth}'


def bump(counts, row, decision_info, reads=0, nominal=None):
    action, certified = decision_info
    counts['jobs'] += 1
    counts['certified' if certified else 'open'] += 1
    counts['later'] += action
    counts['reads'] += reads
    counts['full_action_disagreements'] += int(nominal is not None and nominal != action)
    outcome = category(row['menu'][action]['paid'][0], row['current'][0])
    counts[outcome] += 1


def main():
    rows = json.loads((RAYS/'measurements.json').read_text())
    sites, archive = historical(rows)
    test = sorted((r for r in rows if r['visit'] not in TRAIN), key=lambda r:(r['visit'],r['query']))
    visits = sorted({r['visit'] for r in test})
    full, summaries, caches = defaultdict(Counter), defaultdict(Counter), {}
    radii = defaultdict(Counter)
    for row in test:
        if not row['menu']:
            continue
        tie = int(row['menu'][1]['range'] < row['menu'][0]['range'])
        model = estimators(row, sites)
        scenarios = {}
        for (k, kernel), w in model.items():
            for b in ('nominal','all'):
                ms = [0] if b == 'nominal' else list(MARGINS)
                scenarios[label(k, kernel, b)] = (w[ms],archive[ms])
        scenarios['all-estimators-all'] = (np.concatenate(list(model.values())),np.tile(archive, (len(model),1)))
        for name,(w,y) in scenarios.items():
            for gamma in GAMMAS:
                baseline = choose(w,y,gamma,'shared',tie)
                for mode in ('shared','separate'):
                    ans = baseline if mode == 'shared' else choose(w,y,gamma,mode,tie)
                    for visit in ('all', row['visit']):
                        bump(full[name,gamma,mode,visit],row,ans,reads=int((w.max(axis=(0,1))>0).sum()),nominal=baseline[0])
                    if name in ('k16-uniform-all','all-estimators-all') and gamma==1:
                        for cache_mode in ('cold','persistent'):
                            cache = caches.setdefault((name,mode),np.zeros(len(sites),bool)) if cache_mode=='persistent' else np.zeros(len(sites),bool)
                            online,reads = until_certified(w,y,gamma,mode,tie,cache)
                            if online[1]:
                                assert ans[1] and online[0]==ans[0] or (ans[1] and decision(*intervals(w,y,gamma,mode),online[0])[0]==online[0])
                            else:
                                assert not ans[1]
                            for visit in ('all',row['visit']):
                                bump(summaries[name,mode,cache_mode,visit],row,online,reads,ans[0])
            if name in ('k16-uniform-all','k16-uniform-nominal','all-estimators-all'):
                no_drift=choose(w,y,0,'shared',tie)
                if not no_drift[1]:
                    radius='already_unresolved'
                else:
                    # The first Gamma at which the originally certified action is strictly suboptimal
                    # in some admissible model. Full flipping beyond the support size is redundant.
                    def reversal(g):
                        lo,hi=intervals(w,y,g,'shared')
                        return lo.min() < -TOL if no_drift[0]==0 else hi.max() > TOL
                    left,right=0,len(sites)
                    if not reversal(right):
                        radius='never'
                    else:
                        while left+1<right:
                            mid=(left+right)//2
                            if reversal(mid):right=mid
                            else:left=mid
                        radius=str(right)
                radii[name][radius]+=1
        for v in ('all',row['visit']):
            bump(full['nearest',0,'midpoint',v],row,(tie,False))
    def tidy(rows):
        return {'/'.join(map(str,key)): dict(val) for key,val in rows.items()}
    result={'protocol_sha256': sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
            'registered_test_rows':len(test),'visits':visits,'legal_per_visit':{v:sum(bool(r['menu']) for r in test if r['visit']==v) for v in visits},
            'full':tidy(full),'online':tidy(summaries),'reversal_budget':{k:dict(v) for k,v in radii.items()}}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('wrote',len(full),'full and',len(summaries),'on-demand rows')
    for name in ('k16-uniform-nominal','k16-uniform-all','all-estimators-all'):
        print(name,[(g,full[(name,g,'shared','all')]['certified'], full[(name,g,'separate','all')]['certified']) for g in GAMMAS])
        print(radii[name])
    print({k:v for k,v in summaries.items() if k[-1]=='all'})
if __name__=='__main__':
    main()
