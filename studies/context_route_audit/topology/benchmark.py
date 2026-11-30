"""Real-topology benchmark. Python 3.9+ with a pinned official source checkout."""
import argparse
from collections import deque
from hashlib import sha1, sha256
from heapq import heappop, heappush
import importlib.util
import json
from math import dist, inf
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PIN = '589d091b111333f9e9f9d6cfd021b2eb68435925'
FROZEN = '450ed978027e87583501bd979b4bf0b4f02a9238bf673258eec020bfca6a5167'
FORWARD = (0, 1, 2, 3)
REVERSE = FORWARD[::-1]


def read_source(checkout):
    """Verify each exact working copy against Git objects from the pinned release."""
    listing = subprocess.check_output(['git', '-C', str(checkout), 'ls-tree', '-r', PIN,
                                       '--', 'connectivity'], text=True)
    blobs = {}
    for line in listing.splitlines():
        metadata, path = line.split('\t')
        blobs[path] = metadata.split()[2]

    def checked(name):
        path = 'connectivity/' + name
        data = (checkout / path).read_bytes()
        header = b'blob ' + str(len(data)).encode() + b'\0'
        if sha1(header + data).hexdigest() != blobs[path]:
            raise ValueError(f'Unverified file {name}')
        return data

    scans = checked('scans.txt').decode().splitlines()
    if len(scans) != len(set(scans)):
        raise ValueError('Duplicate scans')
    for number, scan in enumerate(scans, 1):
        yield number, scan, json.loads(checked(scan + '_connectivity.json'))


def largest_graph(data):
    xyz = {i: tuple(row['pose'][p] for p in (3, 7, 11))
           for i, row in enumerate(data) if row['included']}
    graph = {i: {} for i in xyz}
    for i in xyz:
        for j, linked in enumerate(data[i]['unobstructed']):
            if linked and j in xyz:
                if not data[j]['unobstructed'][i] or i == j:
                    raise ValueError('Unexpected nonreciprocal edge or loop')
                if i < j:
                    weight = max(1, round(1000 * dist(xyz[i], xyz[j])))
                    graph[i][j] = graph[j][i] = weight
    remaining = set(graph)
    components = []
    while remaining:
        root = min(remaining)
        component = {root}
        stack = [root]
        while stack:
            unseen = graph[stack.pop()].keys() - component
            stack.extend(unseen)
            component.update(unseen)
        components.append(component)
        remaining.difference_update(component)
    keep = min(components, key=lambda group: (-len(group), min(group)))
    return {i: graph[i] for i in sorted(keep)}, len(xyz), len(components)


def role_order(vertices, prefix):
    return sorted(vertices, key=lambda i: (sha256(f'{prefix}|{i}'.encode()).digest(), i))


def induced_prefix_order(graph, scan):
    order = role_order(graph, scan + '|anchor')
    priority = {v: i for i, v in enumerate(order)}
    root = order[0]
    queue = deque([root])
    seen = {root}
    while queue:
        v = queue.popleft()
        yield v
        for u in sorted(graph[v].keys() - seen, key=priority.get):
            queue.append(u)
            seen.add(u)


def shortest(graph, source):
    distances = {source: 0}
    queue = [(0, source)]
    while queue:
        cost, v = heappop(queue)
        if cost != distances[v]:
            continue
        for u, length in graph[v].items():
            new = cost + length
            if new < distances.get(u, inf):
                distances[u] = new
                heappush(queue, (new, u))
    return distances


def state_search(graph, s, d, c, requirements, budget, to_d, projected):
    """Only complete searches have returnable proof minima. Censored minima remain null."""
    began = perf_counter()
    cap, deadline = (1_000_000, 30) if projected else (12_000, 15)
    marked = sorted(set().union(*requirements, {c})) if projected else sorted(graph)
    bits = {v: 1 << i for i, v in enumerate(marked)}
    targets = [sum(bits[v] for v in proof) for proof in requirements]
    graph_bit = {v: bits.get(v, 0) for v in graph}
    observed = graph_bit[s]
    costs = {(s, observed): 0}
    queue = [(0, s, observed)]
    fixed = [inf] * len(targets)
    context = [inf] * len(targets)
    pops = 0

    def finished(status):
        return dict(status=status, states=len(costs), seconds=perf_counter()-began,
                    context=clip(context, budget) if status == 'complete' else None,
                    fixed=clip(fixed, budget) if status == 'complete' else None)

    while queue:
        if pops % 256 == 0 and perf_counter() - began >= deadline:
            return finished('timeout')
        cost, v, mask = heappop(queue)
        pops += 1
        if cost != costs[v, mask]:
            continue
        if v == d:
            active = [p for p, req in enumerate(targets) if mask & req == req]
            if active:
                winner = active[-1] if mask & bits[c] else active[0]
                fixed[active[0]] = min(fixed[active[0]], cost)
                context[winner] = min(context[winner], cost)
        for u, weight in graph[v].items():
            new = cost + weight
            if new + to_d[u] > budget:
                continue
            mask2 = mask | graph_bit[u]
            key = (u, mask2)
            old = costs.get(key)
            if old is None:
                if len(costs) == cap:
                    return finished('state_cap')
            elif old <= new:
                continue
            costs[key] = new
            heappush(queue, (new, u, mask2))
    return finished('complete')


def branch_minima(lib, graph, s, d, c, requirements):
    """Select a branch by forcing the marker present or absent. Take minima over both."""
    best = [inf] * len(requirements)
    for present, ranking in ((False, FORWARD), (True, REVERSE)):
        forced = {c} if present else set()
        forbidden = set() if present else {c}
        previous = []
        for p in ranking:
            required = set(requirements[p]) | forced
            blockers = lib.blocker_sets(previous, required | {s, d})
            for subset in blockers:
                cost = lib.shortest_visiting_walk(graph, s, d, required, subset | forbidden)
                best[p] = min(best[p], cost)
            previous.append(requirements[p])
    return best


def clip(costs, budget):
    return [cost if cost <= budget else None for cost in costs]


def timed_costs(fn, budget):
    before = perf_counter()
    values = fn()
    return {'minima': clip(values, budget), 'seconds': perf_counter()-before}


def make_cases(lib, graph, scan, number, raw_n, components, scale):
    s, d, c, a, b, e, f, g, h = role_order(graph, f'{scan}|{scale}|roles')[:9]
    to_d = shortest(graph, d)
    itinerary = [s, a, b, e, f, g, h, c, d]
    max_budget = sum(shortest(graph, v)[u] for v, u in zip(itinerary, itinerary[1:]))
    budgets = [to_d[s], to_d[s] + (max_budget - to_d[s]) // 3, max_budget]
    for menu, second in [('distinct', b), ('overlap', a)]:
        req = [{a}, {second}, {e, f}, {g, h}]
        full = state_search(graph, s, d, c, req, max_budget, to_d, False)
        projected = state_search(graph, s, d, c, req, max_budget, to_d, True)
        branch = timed_costs(lambda: branch_minima(lib, graph, s, d, c, req), max_budget)
        fixed = timed_costs(lambda: list(lib.graph_costs(graph, s, d, list(enumerate(req))).values()), max_budget)
        envelope = timed_costs(lambda: [lib.shortest_visiting_walk(graph, s, d, proof, set())
                                        for proof in req], max_budget)
        yield dict(scan_ordinal=number, scale=scale, menu=menu, included_vertices=raw_n,
                   original_components=components, n=len(graph), m=sum(map(len, graph.values()))//2,
                   tracked_sites=len(set.union(*req, {c})), budgets_mm=budgets,
                   full=full, projected=projected, branch=branch, fixed=fixed, envelope=envelope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Pinned official Git checkout')
    parser.add_argument('--historical-compiler', type=Path,
                        default=HERE.parents[1] / 'route_witness_audit' / 'compiler.py')
    parser.add_argument('--output', type=Path, default=HERE, help='Destination for derived results')
    args = parser.parse_args()
    if sha256((HERE / 'PROTOCOL.md').read_bytes()).hexdigest() != FROZEN:
        raise ValueError('Registered protocol hash mismatch')
    spec = importlib.util.spec_from_file_location('historical_compiler', args.historical_compiler)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    args.output.mkdir(exist_ok=True, parents=True)
    ignored = []
    count = 0
    files = args.output / 'rows.jsonl.part'
    with files.open('w') as out:
        for number, scan, data in read_source(args.source):
            count += 1
            entire, raw_n, components = largest_graph(data)
            order = list(induced_prefix_order(entire, scan))
            for scale in ('10', '16', '24', 'full'):
                if scale != 'full' and len(entire) <= int(scale):
                    ignored.append([number, scale, 'prefix_would_duplicate_or_exceed_component'])
                    continue
                if len(entire) < 9:
                    ignored.append([number, scale, 'fewer_than_nine_sites'])
                    continue
                keep = set(entire) if scale == 'full' else set(order[:int(scale)])
                graph = {v: {u: w for u, w in entire[v].items() if u in keep} for v in sorted(keep)}
                for row in make_cases(lib, graph, scan, number, raw_n, components, scale):
                    out.write(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
            out.flush()
            if number % 10 == 0:
                print(f'Completed {number} source buildings', flush=True, file=sys.stderr)
    files.replace(args.output / 'rows.jsonl')
    metadata = dict(source_commit=PIN, verified_git_inputs=count+1, source_scans=count,
                    ignored=ignored, python=platform.python_version(), platform=platform.platform(),
                    protocol_sha256=FROZEN, compiler_sha256=sha256(args.historical_compiler.read_bytes()).hexdigest())
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
