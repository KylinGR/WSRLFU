"""Transport a frozen single-signature gate to the complete unfamiliar-target catalog."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from rollout import freeze
from policy import RecurrentPolicy, World
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avd_recurrent_transfer"))
from collect import catalog

FIT_SHA = "8e015427cd39b95b151bb18e9fd6f97c3906f1a86f2eb01c20411427f6ee37b8"


@torch.inference_mode()
def run(a):
    assert hashlib.sha256(a.fit.read_bytes()).hexdigest() == FIT_SHA
    d = json.loads(a.fit.read_bytes())
    assert (d["detector_cutoff"], d["primary_cutoff"], d["value_cutoff"]) == (.1, 0., 1.)
    network = RecurrentPolicy(a.weights, a.device)
    groups, _ = catalog(a.repo)
    out = {m: [] for m in ("never", "detector", "once")}
    for (room, obj), jobs in sorted(groups.items()):
        world = World(a.actor, room, obj, a.device)
        assert all("bounding_boxes" not in row for row in world.rows.values())
        encoded, allowed = network.encode(world), world.features[-1]
        reference = np.load(a.traces / f"{room}-{obj}.npy", allow_pickle=False)
        wanted = {world.index[frame] for _, _, frame in jobs}
        branches, options = {}, {}
        for lo in range(0, len(world.names), 128):
            current = np.arange(lo, min(lo + 128, len(world.names)))
            origins = current.copy()
            states = None
            for step in range(125):
                q, states = network.step(encoded[current], allowed[current], states)
                raw = q.cpu().numpy()
                acts = raw.argmax(1)
                assert np.array_equal(acts, reference[origins, step]), (room, obj, step)
                for i in np.flatnonzero(acts == 0):
                    origin, location = int(origins[i]), int(current[i])
                    if origin not in wanted:
                        continue
                    edges = world.successors[location]
                    legal = [j for j in range(1, 7) if edges[j] != location]
                    source = world.rows[world.names[location]].get("faster_rcnn_proposals")
                    conf = float(source[3][obj-1]) if source else 0.
                    eligible = bool(legal and step < 124)
                    options[origin] = dict(step=step+1, frame=world.names[location], raw_confidence=conf, eligible=eligible)
                    if eligible:
                        move = max(legal, key=lambda j: (raw[i,j], -j))
                        state = [(c[i:i+1].clone(), h[i:i+1].clone()) for c,h in states]
                        branches[origin] = (location, move, state)
                active = acts != 0
                if not np.any(active):
                    break
                current = world.successors[current[active], acts[active]]
                origins = origins[active]
                states = [(c[active], h[active]) for c, h in states]

        suffixes = {}
        for lo in range(0, len(branches), 128):
            ids = sorted(branches)[lo:lo+128]
            locations = np.asarray([world.successors[branches[i][0], branches[i][1]] for i in ids])
            states = [(torch.cat([branches[i][2][j][0] for i in ids]), torch.cat([branches[i][2][j][1] for i in ids])) for j in range(3)]
            remaining = np.asarray([125-options[i]["step"] for i in ids])
            for i in ids:
                cur, move, _ = branches[i]
                suffixes[i] = [[world.names[cur], 0, move, world.names[world.successors[cur, move]]]]
            while len(ids):
                q, states = network.step(encoded[locations], allowed[locations], states)
                acts = q.argmax(1).cpu().numpy()
                nxt = world.successors[locations, acts]
                for origin,cur,act,dest in zip(ids, locations, acts, nxt):
                    suffixes[origin].append([world.names[cur], int(act), int(act), world.names[dest] if act else None])
                remaining -= 1
                mask = (acts != 0) & (remaining > 0)
                ids = [i for i, m in zip(ids, mask) if m]
                locations, remaining = nxt[mask], remaining[mask]
                states = [(c[mask], h[mask]) for c, h in states]

        for suite, idx, initial in jobs:
            origin = world.index[initial]
            current = origin
            baseline = []
            for ac in reference[origin]:
                assert ac >= 0
                dest = world.successors[current, ac]
                baseline.append([world.names[current], int(ac), int(ac), world.names[dest] if ac else None])
                if not ac:
                    break
                current = dest
            signature = options.get(origin)
            for mode in out:
                defer = bool(signature and signature["eligible"] and (mode == "once" or (mode=="detector" and signature["raw_confidence"]<d["detector_cutoff"])))
                events = baseline[:-1] + suffixes[origin] if defer else baseline
                first = dict(signature, chosen_deferral=defer) if signature else None
                out[mode].append(dict(ticket=[suite, idx, obj, initial, room], events=events, first=first))
        print(room, obj, len(jobs), len(options), len(branches), flush=True)
    assert all(len(rows)==1930 for rows in out.values())
    freeze(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("repo", "actor", "weights", "fit", "traces", "out"):
        p.add_argument(arg,type=Path)
    p.add_argument("--device",default="cuda")
    run(p.parse_args())
