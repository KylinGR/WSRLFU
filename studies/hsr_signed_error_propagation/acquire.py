"""Replay the fixed policies using granted native clouds and held-out-room cutoffs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'hsr_learned_patrol'))
from replay_learned import Context, NativeBroker, PatrolReader, population, start


def run_episode(room, old, cards, directory, provider, reader, cuts, mode, split=None):
    names = sorted(c['name'] for c in cards)
    appearance = {c['name']: c for c in cards}
    source = {n: [old, appearance[n]['plane'], -1] for n in names}
    priority = source.copy()
    dates = []
    for lag in (1, 2, 3):
        visit = old + lag
        day = provider.day(room, visit)
        rows = {}
        order = {}
        for n in names:
            order[n] = sorted(directory, key=lambda p: (float(np.linalg.norm(directory[p]-directory[priority[n][1]])), p))
            rows[n] = dict(prior_plane=priority[n][1], source=source[n], route_source=priority[n],
                           asked=[], pick=None, answer='open', how=None, active=True, wrote=False)
        choices = {}
        for _ in range(1 if lag == 1 else 2):
            requests = {}
            for n in names:
                if n in choices:
                    continue
                p = next((p for p in order[n] if p not in day.spent), None)
                if p is not None:
                    requests[n] = p
                    rows[n]['asked'].append(p)
            if not requests:
                break
            day.purchase(requests)
            for n in names:
                if n in choices:
                    continue
                choice = reader.pick(day.cache, room, visit, appearance[n], cuts['0.8'])
                if choice is None:
                    continue
                pick, new = choice
                allowed = mode != 'never'
                if mode in ('high', 'strict_appearance'):
                    strict = reader.pick(day.cache, room, visit, appearance[n], cuts['0.9'])
                    allowed = strict is not None and (strict[0]['plane'], strict[0]['local']) == (pick['plane'], pick['local'])
                elif mode in ('same_surface','aligned_appearance'):
                    allowed = pick['plane'] == priority[n][1]
                channels = mode if split == (n, lag) else 'both'
                if mode == 'always_appearance':
                    channels = 'appearance'
                elif mode == 'always_route':
                    channels = 'route'
                elif mode in ('strict_appearance','aligned_appearance') and not allowed:
                    channels, allowed = 'route', True
                choices[n] = (pick, new, allowed, channels)
                rows[n].update(pick=pick, answer='current', how='own' if requests.get(n)==pick['plane'] else 'peer')
        for n in names:
            if n in choices:
                pick, new, allowed, channels = choices[n]
                update = [visit, pick['plane'], pick['local']]
                if allowed and channels != 'neither':
                    if channels != 'route':
                        source[n], appearance[n] = update, new
                    if channels != 'appearance':
                        priority[n] = update
                    rows[n]['wrote'] = True
            rows[n].update(next_source=source[n], next_route_source=priority[n])
        dates.append(dict(visit=visit, lag=lag, opened=sorted(day.spent), rows=rows,
                          pcd_bytes=sum(day.spent.values()), table_bytes=day.table_bytes, rounds=day.rounds))
    return dict(room=room, old=old, names=names, dates=dates)


def main(args):
    data = args.original.read_bytes()
    canonical = json.loads((HERE.parent/'hsr_learned_patrol/verification.json').read_bytes())['trace_sha256']
    assert hashlib.sha256(data).hexdigest() == canonical
    original = json.loads(gzip.decompress(data))
    provider = NativeBroker(args.work, args.geometry)
    gates, splits = {}, {}
    for room, old, cohort, route, classic, _ in population(args.visual, args.work):
        key = f'{room}/{old}/0.8/full/0/scope'
        ref = original['runs'][key]['episode']
        context = Context(args.prep, room, classic)
        cuts = json.loads((args.prep/'cutoffs'/f'{room}.json').read_bytes())
        def episode(mode, split=None):
            reader = PatrolReader(context,'full',0)
            return run_episode(room, old, start(reader,cohort,old,args.prep,room), route, provider,reader,cuts,mode,split)
        gated = {mode:episode(mode) for mode in ('always','never','high','same_surface')}
        assert gated['always'] == ref, key
        gates[key] = gated
        groups = []
        for case in original['variants']:
            if case['baseline'] != key:
                continue
            split = tuple(case['skip'])
            blocks = {mode:episode(mode,split) for mode in ('neither','appearance','route')}
            assert blocks['neither'] == case['episode'], (key, split)
            groups.append(dict(skip=split, appearance=blocks['appearance'], route=blocks['route']))
        splits[key] = groups
        print(room, old, len(groups), flush=True)
    assert len(gates) == 11 and sum(map(len,splits.values())) == 63
    args.out.write_bytes(gzip.compress(json.dumps(dict(gates=gates,splits=splits),sort_keys=True,separators=(',',':')).encode(),mtime=0))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','visual','geometry','prep','original','out'):
        p.add_argument(name,type=Path)
    main(p.parse_args())
