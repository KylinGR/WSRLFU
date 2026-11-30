"""Use the physical-frame portions of CTU's public TurtleBot HDF5."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'field_acquisition'))

URL = 'https://data.ciirc.cvut.cz/public/projects/2021RealWorldNavigation/datasets/turtle_room_compiled.hdf5'
SIZE = 7433088896
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def rows(grid):
    allowed = (grid >= 0).any(axis=3).all(axis=2)
    jobs = []
    for x, y in zip(*np.where(allowed)):
        for yaw in range(4):
            # A right-hand preview sees the neighboring right branch from one cell back.
            start = (int(x), int(y), yaw)
            scout = (int(x), int(y), (yaw - 1) % 4)
            endpoints = []
            for turn in [1, -1]:
                ang = (yaw + turn) % 4
                dx, dy = DIRS[ang]
                p = (int(x + dx), int(y + dy), ang)
                if not (0 <= p[0] < allowed.shape[0] and 0 <= p[1] < allowed.shape[1] and allowed[p[:2]]):
                    break
                ids = grid[p]
                if sum(ids >= 0) < 2:
                    break
                endpoints.append(p)
            if len(endpoints) != 2:
                continue
            xs = [x, endpoints[0][0], endpoints[1][0]]
            part = 'fit' if max(xs) <= 8 else 'test' if min(xs) >= 11 else 'buffer'
            jobs.append(dict(key=start, scout=scout, branches=endpoints, part=part))
    return jobs


def fetch(cache, dest):
    import h5py
    from range_file import RangeFile
    stream = RangeFile(URL, SIZE, cache, block=1048576, budget=145_000_000)
    with h5py.File(stream, 'r') as f:
        g = f['grid'][:]
        jobs = rows(g)
        if dest is None:
            for part in ['fit', 'buffer', 'test']:
                group = [r for r in jobs if r['part'] == part]
                print(part, len(group), len({r['key'][:2] for r in group}), sorted({r['key'][0] for r in group}))
            return
        arrays = {'grid': g, 'positions': f['positions'][:]}
        for key in ['images', 'depths']:
            src = f['84x84/' + key]
            arrays[key] = np.concatenate([src[i:i+96] for i in range(0, len(src), 96)])
        np.savez(dest, **arrays)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--dest')
    args = p.parse_args()
    fetch(args.cache, args.dest)
