"""Causal acquisitions from one closed archive, with range access gated by a packet decision."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SIBLING = HERE.parent / "stata_floor_return"
sys.path.insert(0, str(SIBLING))
from audit import native_pose, centers_from_pose, classify, earliest
from oracle import attainable

DEVELOPMENT = "2012-01-27-07-37-01"
UNKNOWN = 2
RANK = 32
POLICIES = ("scope", "fields", "any_new", "phase0", "phase1", "phase2", "phase3", "dense")


def load_return(raw_root, session, parts):
    initial = raw_root / f"{session}_part{parts[0]}.poses"
    _, centers = centers_from_pose(*native_pose(initial))
    returning = raw_root / f"{session}_part{parts[1]}"
    times, pose = native_pose(returning.with_suffix(".poses"))
    # Oracle construction is separate from policy input. Use the independently
    # verified Cartesian native-ray implementation, taking its primary radius.
    all_states, metadata = classify(returning.with_suffix(".scans"), times, pose, centers, [], 1)
    states = all_states[1]
    block_id = (times - times[0]) // 1_000_000
    windows = np.unique(block_id)
    assert np.array_equal(windows, np.arange(len(windows)))
    starts = np.searchsorted(block_id, windows)
    ends = np.r_[starts[1:], len(times)]
    feature_rows = []
    outcomes = np.full((len(windows), 10, 4), UNKNOWN, dtype=np.uint8)
    witness_times = np.full_like(outcomes, -1, dtype=np.int64)
    for w, (start, end) in enumerate(zip(starts, ends)):
        x, y, heading = pose[start]
        offset = centers - (x, y)
        distance = np.linalg.norm(offset, axis=1)
        camera = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
        feature_rows.append(((offset @ camera) * (np.log1p(distance) / np.maximum(distance, 1e-12))[:, None]).reshape(10, 4, 2))
        for j in range(40):
            cert = earliest(times[start:end], states[start:end, j])
            if cert:
                outcomes[w, j // 4, j % 4] = cert["value"]
                witness_times[w, j // 4, j % 4] = cert["end_us"]
    return dict(features=np.asarray(feature_rows), responses=outcomes, stamps=witness_times,
                frames=ends-starts, times=times[starts], metadata=metadata, session=session)


def neighbors(tree, inputs, library):
    """Retain a deterministic library order for equal distances at the boundary."""
    flat = inputs.reshape(-1, 8)
    distance, index = tree.query(flat, k=RANK+1)
    for j in np.flatnonzero(np.isclose(distance[:, RANK-1], distance[:, RANK], rtol=0, atol=1e-12)):
        square = np.sum((library-flat[j])**2, axis=1)
        index[j, :RANK] = np.lexsort((np.arange(len(square)), square))[:RANK]
    return index[:, :RANK]


class Acquirer:
    def __init__(self, full, jobs):
        coordinates = full["features"][:, jobs].reshape(-1, 4, 2)
        responses = full["responses"][:, jobs].reshape(-1, 4)
        self.coords = np.concatenate([np.roll(coordinates, k, axis=1) for k in range(4)]).reshape(-1, 8)
        self.library = np.concatenate([np.roll(responses, k, axis=1) for k in range(4)])
        self.tree = cKDTree(self.coords)
        empirical = self.library[neighbors(self.tree, coordinates, self.coords)]
        self.thresholds = {}
        for mask in range(1, 16):
            for policy in ("scope", "fields", "any_new"):
                scores = self.score(empirical, mask, policy)
                values = [0.]
                for _ in range(3):
                    values.append(float(np.maximum(scores, values[-1]).mean()))
                self.thresholds[mask, policy] = values

    def retrieve(self, current_coordinates):
        # Only current start-pose geometry is accepted by this entry point.
        index = neighbors(self.tree, np.array([current_coordinates]), self.coords)[0]
        return self.library[index]

    @staticmethod
    def score(observations, mask, goal):
        chosen = observations[..., [i for i in range(4) if mask & 1 << i]]
        supported = chosen != UNKNOWN
        count = supported.sum(axis=-1).mean(axis=-1)
        if goal == "fields":
            return count
        if goal == "any_new":
            return supported.any(axis=-1).mean(axis=-1) + .0001*count
        affirmative = (chosen == 1).any(axis=-1)
        all_clear = (chosen == 0).all(axis=-1)
        return (affirmative | all_clear).mean(axis=-1) + .0001*count

    def buy(self, policy, contract, w, outstanding, now):
        if policy == "dense":
            return True
        if policy.startswith("phase"):
            return w % 4 == int(policy[-1])
        goal = "fields" if contract == "raw" and policy == "scope" else policy
        if w % 4 == 3:
            return True
        predicted = self.retrieve(now)
        score = self.score(predicted, outstanding, goal)
        return score > self.thresholds[outstanding, goal][3-w%4]


def licensed(receipts, contract):
    if contract == "status" and 1 in receipts:
        return (1,)
    if UNKNOWN in receipts:
        return None
    return tuple(receipts) if contract == "raw" else (0,)


class Source:
    def __init__(self, archive, job, forbidden=None):
        self.archive = archive
        self.job = job
        self.forbidden = set() if forbidden is None else set(forbidden)

    def buy(self, w):
        if w in self.forbidden:
            raise AssertionError("decision would consume previously unread evidence")
        return (self.archive["responses"][w, self.job], self.archive["stamps"][w, self.job],
                int(self.archive["frames"][w]))


def episode(archive, acquirer, job, contract, policy, forbidden=None):
    source = Source(archive, job, forbidden)
    receipt = [UNKNOWN]*4
    supporting = [None]*4
    bought = []
    acquired_frames = 0
    last_epoch = -1
    answer = None
    elapsed = None
    for w, current_pose in enumerate(archive["features"][:, job]):
        if policy != "dense" and w//4 == last_epoch:
            continue
        mask = sum(1 << i for i in range(4) if receipt[i] == UNKNOWN)
        if not acquirer.buy(policy, contract, w, mask, current_pose):
            continue
        obs, stamps, length = source.buy(w)
        acquired_frames += length
        bought.append(w)
        last_epoch = w//4
        for i in sorted(range(4), key=lambda ix: stamps[ix]):
            if obs[i] == UNKNOWN or receipt[i] != UNKNOWN:
                continue
            receipt[i] = int(obs[i])
            supporting[i] = [w, int(stamps[i])]
            answer = licensed(receipt, contract)
            if answer is not None:
                elapsed = (int(stamps[i]) - int(archive["times"][0]))/1e6
                break
        if answer is not None:
            break
    return dict(job=job, contract=contract, policy=policy, bought=bought, frames=acquired_frames,
                seconds=elapsed, answer=answer, receipts=receipt, supporting=supporting)


def validate(records, archive):
    checks = 0
    for row in records:
        for i, s in enumerate(row["supporting"]):
            if s is None:
                assert row["receipts"][i] == UNKNOWN
                continue
            w, stamp = s
            assert w in row["bought"] and archive["stamps"][w, row["job"], i] == stamp
            assert archive["responses"][w, row["job"], i] == row["receipts"][i]
            checks += 1
        assert row["answer"] == licensed(row["receipts"], row["contract"])
        if row["policy"] != "dense":
            assert len({w//4 for w in row["bought"]}) == len(row["bought"])
    return checks


def run(archive, training, pilot):
    records = []
    parity = 0
    for anchor in range(5):
        model = Acquirer(training, [j for j in range(10) if not pilot or j//2 != anchor])
        for job in (2*anchor, 2*anchor+1):
            for contract in ("status", "raw"):
                for policy in POLICIES:
                    out = episode(archive, model, job, contract, policy)
                    forbidden = set(range(len(archive["times"]))) - set(out["bought"])
                    assert episode(archive, model, job, contract, policy, forbidden) == out
                    records.append(out)
            scope,fields=[next(row for row in records if row["policy"]==p and row["contract"]=="raw" and row["job"]==job) for p in ("scope","fields")]
            assert {k:v for k,v in scope.items() if k != "policy"} == {k:v for k,v in fields.items() if k != "policy"}
            parity += 1
    summary = {}
    for contract in ("status","raw"):
        dense = {r["job"]:r for r in records if r["contract"]==contract and r["policy"]=="dense"}
        for policy in POLICIES:
            rows=[r for r in records if r["policy"]==policy and r["contract"]==contract]
            terminal=[r for r in rows if r["answer"] is not None]
            mismatched=[r["job"] for r in terminal if r["answer"] != dense[r["job"]]["answer"]]
            summary[contract,policy]=dict(jobs=len(rows),reported=len(terminal),frames=sum(r["frames"] for r in rows),
                packets=sum(len(r["bought"]) for r in rows),known_components=sum(sum(v != UNKNOWN for v in r["receipts"]) for r in rows),
                disagree_with_dense=mismatched,answer_job_ids=[r["job"] for r in terminal])
    upper = {contract:[j for j in range(10) if attainable(archive["responses"][:,j], contract=="status")]
             for contract in ("status","raw")}
    for (contract,policy), row in summary.items():
        if policy != "dense":
            assert set(row["answer_job_ids"]).issubset(upper[contract])
    return dict(route=archive["session"],development=pilot,source=archive["metadata"],capacity_oracle=upper,
                receipts_checked=validate(records,archive),raw_parities=parity,causal_replays_checked=len(records),
                summary={contract:{p:summary[contract,p] for p in POLICIES} for contract in ("status","raw")}, records=records)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=Path("/tmp/semantic-stata-return"))
    args=parser.parse_args()
    archive=load_return(args.raw, DEVELOPMENT, [1,3])
    result=run(archive,archive,True)
    (HERE/"development.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result['summary'], indent=2))


if __name__=="__main__":
    main()
