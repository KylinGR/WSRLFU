"""Prospective paired view-selection analysis on CTU physical captures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from source import rows


def rgb_feature(image):
    img = image.astype(np.float64) / 255
    pooled = img.reshape(4, 21, 4, 21, 3).mean(axis=(1, 3)).ravel()
    hist = [np.histogram(img[..., c], bins=8, range=(0, 1))[0] / (84 * 84) for c in range(3)]
    return np.concatenate([pooled, *hist])


def median_code(frame):
    patch = frame[30:54, 30:54]
    valid = patch[patch > 0]
    return float(np.median(valid)) if len(valid) >= .8 * patch.size else None


def digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def extract(database, out):
    with np.load(database) as data:
        grid, images, depths = (data[k] for k in ['grid', 'images', 'depths'])
        samples = rows(grid)
        raw = {'version': 1, 'rgb': {}, 'ranges': {}, 'jobs': []}
        parts = {'fit': set(), 'test': set()}
        for job in samples:
            split = job['part']
            if split == 'buffer':
                continue
            photo = int(grid[job['key']][0])
            scout = int(grid[job['scout']][0])
            branches = [list(map(int, grid[p][:2])) for p in job['branches']]
            for idx in (photo, scout):
                idxstr = str(idx)
                if idxstr not in raw['rgb']:
                    raw['rgb'][idxstr] = dict(feature=rgb_feature(images[idx]).tolist(), sha256=digest(images[idx]))
            for a, b in branches:
                assert a != b
                for idx in (a, b):
                    idxstr = str(idx)
                    if idxstr not in raw['ranges']:
                        raw['ranges'][idxstr] = dict(code=median_code(depths[idx]), sha256=digest(depths[idx]))
            parts[split].update([photo, scout, *sum(branches, [])])
            raw['jobs'].append(dict(key=job['key'], part=split, start=photo, scout=scout, branches=branches))
        assert parts['fit'].isdisjoint(parts['test'])
        raw['source_ids'] = {s: len(v) for s, v in parts.items()}
        Path(out).write_text(json.dumps(raw, separators=(',', ':')) + '\n')


def signs(row, all_ranges, threshold, capture):
    signs = []
    for pair in row['branches']:
        val = all_ranges[str(pair[capture])]['code']
        signs.append(-1 if val is None else int(val >= threshold))
    return np.asarray(signs)


def nearest(dist, allowed):
    candidates = np.flatnonzero(allowed)
    assert len(candidates) >= 12
    return candidates[np.argsort(dist[candidates], kind='stable')[:12]]


def predict(table, idx):
    return table[idx].mean(axis=0).argmax(axis=1)


def calculate(data):
    jobs = data['jobs']
    fit = [r for r in jobs if r['part'] == 'fit']
    test = [r for r in jobs if r['part'] == 'test']
    ranges = data['ranges']
    first = {b[0] for r in fit for b in r['branches']}
    threshold = float(np.median([ranges[str(i)]['code'] for i in sorted(first) if ranges[str(i)]['code'] is not None]))
    wanted = np.arange(2)[:, None]
    fit_sources = np.array([signs(r, ranges, threshold, 0) for r in fit])
    fit_checks = np.array([signs(r, ranges, threshold, 1) for r in fit])
    success = (fit_sources[:, None, :] == wanted) & (fit_checks[:, None, :] == wanted)
    all_rgb = data['rgb']
    scale_ids = sorted({r[k] for r in fit for k in ['start','scout']})
    scale = np.maximum(.05, np.std([all_rgb[str(i)]['feature'] for i in scale_ids], axis=0))

    def feature(row, view):
        return np.asarray(all_rgb[str(row[view])]['feature']) / scale

    initial = np.array([feature(r, 'start') for r in fit])
    sides = np.array([feature(r, 'scout') for r in fit])

    def distance(row, side=False):
        d = np.mean((initial - feature(row, 'start')) ** 2, axis=1)
        if side:
            d += np.mean((sides - feature(row, 'scout')) ** 2, axis=1)
        return d

    cols = np.array([r['key'][0] for r in fit])
    # Cross-fitting measures whether a purchased image helps select a corroborating branch.
    cross_gain = []
    for i, row in enumerate(fit):
        eligible = abs(cols - cols[i]) > 1
        choices = [predict(success, nearest(distance(row, side), eligible)) for side in [False, True]]
        def rewards(branches):
            return success[i, np.arange(2), branches].astype(float)
        cross_gain.append(rewards(choices[1]) - rewards(choices[0]))
    cross_gain = np.asarray(cross_gain)
    eligible = np.ones(len(fit), dtype=bool)
    fixed = success.mean(axis=0).argmax(axis=1)
    prices = [0., .02, .05, .10, .20]
    outcomes = []
    for row in test:
        d = distance(row)
        near = nearest(d, eligible)
        initial_act = predict(success, near)
        gain = cross_gain[near].mean(axis=0)
        # Counterfactual rollouts are distinct. A paid rollout opens its image only here.
        def after_purchase():
            return predict(success, nearest(distance(row, side=True), eligible))
        for q in [0, 1]:
            choices = {'fixed': (int(fixed[q]), False), 'initial': (int(initial_act[q]), False),
                       'blind': (int(initial_act[q]), True), 'sighted': (int(after_purchase()[q]), True)}
            for price in prices:
                buy = bool(gain[q] > price)
                act = after_purchase()[q] if buy else initial_act[q]
                choices['adaptive_' + format(price, '.2f')] = (int(act), buy)
            result = dict(key=row['key'], request=q, actors={})
            for name, (a, buy) in choices.items():
                i, j = row['branches'][a]
                obs = ranges[str(i)]['code']
                issued = obs is not None and int(obs >= threshold) == q
                check = ranges[str(j)]['code']
                grounded = issued and check is not None and int(check >= threshold) == q
                result['actors'][name] = dict(branch=a, buy=buy, issued=bool(issued),
                    corroborated=bool(grounded), source=i if issued else None)
            # All alternative endpoint outcomes are accessed only by the offline evaluator.
            result['oracle'] = bool(np.any((signs(row, ranges, threshold, 0)==q) & (signs(row, ranges, threshold, 1)==q)))
            outcomes.append(result)
    summary = dict(threshold=threshold, n_fit=len(fit), n_test=len(test), n_workorders=len(outcomes),
                   fit_unique_first_endpoints=len(first), fit_test_source_ids=data['source_ids'],
                   fixed_choice_left0_right1=fixed.tolist(), oracle=sum(r['oracle'] for r in outcomes))
    totals = {}
    for n in outcomes[0]['actors']:
        group = [r['actors'][n] for r in outcomes]
        totals[n] = {key: sum(r[key] for r in group) for key in ['buy', 'issued', 'corroborated']}
        totals[n]['right'] = sum(r['branch'] for r in group)
        totals[n]['disputed'] = totals[n]['issued'] - totals[n]['corroborated']
    summary['policies'] = totals
    summary['orders'] = {str(q): {name: int(sum(r['actors'][name]['corroborated'] for r in outcomes if r['request']==q)) for name in totals} for q in [0,1]}
    summary['changed_branches_after_preview'] = sum(r['actors']['initial']['branch'] != r['actors']['sighted']['branch'] for r in outcomes)
    summary['matched_order_changes'] = {name: sum(outcomes[i]['actors'][name]['branch'] != outcomes[i+1]['actors'][name]['branch'] for i in range(0,len(outcomes),2)) for name in totals}
    def delta(r, name, price):
        v = r['actors'][name]
        return float(v['corroborated']) - price*v['buy'] - r['actors']['initial']['corroborated']
    columns = sorted(set(r['key'][0] for r in outcomes))
    summary['sensitivity'] = {}
    for price in prices:
        name = 'adaptive_' + format(price, '.2f')
        ds = np.array([delta(r, name, price) for r in outcomes])
        x = np.array([r['key'][0] for r in outcomes])
        summary['sensitivity'][name] = dict(mean_utility_change=float(ds.mean()),
            by_column={str(c):float(ds[x==c].mean()) for c in columns},
            leave_one_column=[float(ds[x!=c].mean()) for c in columns])
    return summary, outcomes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', help='extract numerical features from the original physical frames')
    parser.add_argument('--trials', default='measurements.json')
    parser.add_argument('--result', default='results.json')
    parser.add_argument('--decisions', default='decisions.json')
    args = parser.parse_args()
    if args.source:
        extract(args.source,args.trials)
    summary, rows_out = calculate(json.loads(Path(args.trials).read_text()))
    for p, obj in [(args.result, summary),(args.decisions, rows_out)]:
        Path(p).write_text(json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n')
    print(json.dumps(summary, indent=2))
