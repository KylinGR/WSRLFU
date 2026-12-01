"""Score declared spatial scopes for the same revisits in publisher point data."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'obchange_reopened_positions'
sys.path.insert(0, str(ORIGINAL))
from extract import MD5, checksum, parse_labels, xyz


def collect(archive):
    if checksum(archive) != MD5:
        raise ValueError('Publisher digest mismatch')
    observations = defaultdict(list)
    flags = Counter()
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('_GT.anno'):
                continue
            room, scene, _, plane, _ = name.split('/')
            points = xyz(z, name.removesuffix('_GT.anno') + '.pcd')
            for label, indices, floor in parse_labels(z.read(name)):
                flags[str(floor)] += 1
                if len(indices) and (indices.min() < 0 or indices.max() >= len(points)):
                    raise ValueError(name)
                group = points[np.unique(indices)]
                group = group[np.isfinite(group).all(axis=1)]
                if len(group) >= 32:
                    key = (room, int(scene.removeprefix('scene')), label)
                    observations[key].append(dict(plane=int(plane), floor=bool(floor),
                                                  n=len(group), xy=np.median(group.astype(float)[:, :2], axis=0).tolist()))
    return observations, flags


def score(archive, output):
    observations, flags = collect(archive)
    with gzip.open(ORIGINAL/'decisions.json.gz') as f:
        jobs = json.load(f)
    source = json.loads((ORIGINAL/'observations.json').read_bytes())['visits']
    all_counts = Counter()
    by_room = defaultdict(Counter)
    records = []
    for job in jobs:
        room, old, visit, name = (job[k] for k in ('room', 'prior', 'current', 'name'))
        previous_plane = source[f'{room}/{old}']['planes'][str(job['old_plane'])]
        current_planes = source[f'{room}/{visit}']['planes']
        order = sorted(map(int, current_planes), key=lambda i: (math.dist(previous_plane['table'][:3], current_planes[str(i)]['table'][:3]), i))
        items = observations.get((room, visit, name), [])
        table = [r for r in items if not r['floor']]
        floor = [r for r in items if r['floor']]
        first = lambda obs: min((order.index(r['plane'])+1 for r in obs), default=None)
        if bool(table) != job['runs']['geometry']['now']:
            raise ValueError('Original target eligibility discrepancy')
        if table and first(table) != len(job['runs']['geometry']['current_planes']):
            raise ValueError('Original source order discrepancy')
        category = 'both' if table and floor else 'support_only' if table else 'floor_only' if floor else 'neither'
        ambiguous = any(math.dist(u['xy'], v['xy']) > .05 for i,u in enumerate(items) for v in items[i+1:])
        metrics = [category]
        if floor and not table and ambiguous:
            metrics.append('floor_only_multiple_positions')
        if table and first(items) < first(table):
            metrics.append('earlier_with_room_scope')
        all_counts.update(metrics)
        by_room[room].update(metrics)
        records.append(dict(room=room, prior=old, current=visit, name=name, category=category, ambiguous=ambiguous,
                            first_support=first(table), first_any=first(items), qualifying_floor_points=[r['n'] for r in floor]))
    report = dict(archive_md5=MD5, jobs=len(jobs), annotation_counts=dict(flags), counts=all_counts,
                  by_room=by_room, records=records)
    output.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(dict(all_counts), dict(flags), len(jobs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    cli.add_argument('--output', type=Path, default=HERE/'results.json')
    args = cli.parse_args()
    score(args.archive, args.output)
