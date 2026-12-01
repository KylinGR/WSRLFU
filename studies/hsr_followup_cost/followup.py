"""Evaluate persistent subscriber responses behind an identical dated HSR read schedule."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hsr_semantic_memory"))
from run import episode
from extract import MD5, checksum, parse_labels, xyz


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_prefix(full, frozen):
    n = len(frozen["opened"])
    for key in ("room", "anchor", "initial", "weak_origins"):
        assert full[key] == frozen[key]
    for key in ("opened", "costs"):
        assert full[key][:n] == frozen[key]
    assert len(full["names"]) == len(frozen["names"])
    for a, b in zip(full["names"], frozen["names"]):
        assert a["dates"][:n] == b["dates"]
        for key in ("name", "target", "origin_plane"):
            assert a[key] == b[key]
    return n


def raw_witnesses(archive):
    """Identify positives from original publisher masks, independently of policy records."""
    assert checksum(archive) == MD5
    paid = defaultdict(dict)
    broad = defaultdict(set)
    nfiles = 0
    with ZipFile(archive) as z:
        for gt in sorted(f for f in z.namelist() if f.endswith("_GT.anno")):
            room, scene, _, p, _ = gt.split("/")
            date, plane = int(scene[5:]), int(p)
            arr = xyz(z, gt.removesuffix("_GT.anno") + ".pcd")
            candidates = defaultdict(list)
            for name, source_indices, floor in parse_labels(z.read(gt)):
                index = np.unique(source_indices)
                assert len(index) and index.min() >= 0 and index.max() < len(arr)
                points = arr[index]
                points = points[np.isfinite(points).all(axis=1)]
                if len(points) < 32:
                    continue
                key = (room, date, name)
                broad[key].add(plane)
                if not floor:
                    center = np.median(points[:, :2].astype(float), axis=0)
                    candidates[name].append((len(points), center))
            for name, clusters in candidates.items():
                if all(np.linalg.norm(a[1]-b[1]) <= 0.05 for a in clusters for b in clusters):
                    largest = max(clusters, key=lambda c: c[0])
                    paid[room, date, name][plane] = largest[1].tolist()
            nfiles += 1
    return paid, broad, nfiles


def consume(schedule, due_keys, access, close_on_gone, reissue):
    """An external subscriber consumes only published, already-purchased name/location events."""
    pending = set()
    sent = {}
    for visit, acquired in schedule:
        if reissue:
            pending.update(key for key in due_keys if key[-1] < visit and key not in sent)
        for key in sorted(pending):
            matches = access.get((key[0], visit, key[2]), {})
            usable = sorted(set(acquired).intersection(matches))
            if usable:
                plane = usable[0]
                sent[key] = (visit, plane, matches[plane])
        pending.difference_update(sent)
        if not close_on_gone:
            pending.update(key for key in due_keys if key[-1] == visit)
    return sent


def load_jobs(archive, observations, trace):
    source = json.loads(observations.read_bytes())
    assert source["md5"] == MD5
    visits = defaultdict(list)
    for visit in source["visits"].values():
        visits[visit["room"]].append(visit)
    for group in visits.values():
        group.sort(key=lambda v: v["visit"])
    record = json.loads(gzip.decompress(trace.read_bytes()))
    paid, broad, nfiles = raw_witnesses(archive)
    episodes = {}
    costs = Counter()
    surface_ledger = []
    jobs = {}
    for held in record["H2/shared/2/dormant"]:
        room, anchor = held["room"], held["anchor"]
        group = visits[room]
        start = next(i for i, item in enumerate(group) if item["visit"] == anchor)
        full = episode(group, start, len(group)-start-2, "dormant", 2, "shared")
        assert check_prefix(full, held) == 3
        episodes[room, anchor] = full
        for delta, (opened, cost) in enumerate(zip(full["opened"], full["costs"]), 1):
            key = "prefix" if delta == 1 else "original_followup" if delta <= 3 else "continuation"
            date = group[start+delta]["visit"]
            assert cost["bundles"] == len(opened)
            costs[key + "_surfaces"] += cost["bundles"]
            costs[key + "_bytes"] += cost["bytes"]
            surface_ledger.append((room, anchor, date, opened))
        for origin in full["names"]:
            if not origin["target"]:
                continue
            name = origin["name"]
            for index, row in enumerate(origin["dates"][:3]):
                if index == 0 or row["answer"] != "gone":
                    continue
                due = row["visit"]
                ticket = (room, anchor, name, due)
                assert ticket not in jobs and not row["asked"] and not row["active_start"]
                series = []
                still_waiting = True
                for step, later in enumerate(origin["dates"][index+1:], index+1):
                    date = later["visit"]
                    key = (room, date, name)
                    acquired = set(full["opened"][step])
                    observed = set(paid.get(key, {}))
                    assert set(later["seen_in_audit"]) == observed
                    readable = sorted(acquired & observed)
                    delivered = bool(readable)
                    assert (later["answer"] == "current") == delivered
                    if delivered:
                        assert later["hit_plane"] in readable
                    if still_waiting:
                        assert not later["active_start"] and not later["asked"]
                        if delivered:
                            assert later["how"] == "peer"
                            still_waiting = False
                    series.append(dict(visit=date, acquired=delivered, ceiling=bool(observed),
                                       room_witness=bool(broad.get(key))))
                due_key = (room, due, name)
                jobs[ticket] = dict(due_witness=int(bool(broad.get(due_key))), future=series)
    for earlier in record["H3/shared/2/dormant"]:
        full = episodes[earlier["room"], earlier["anchor"]]
        assert check_prefix(full, earlier) == 4
    assert len(jobs) == len({(r,n,d) for r,_,n,d in jobs}) == 31
    assert sum(job["due_witness"] for job in jobs.values()) == 10
    delivered = closed = reissued = 0
    for (room, anchor), ep in episodes.items():
        own_jobs = {key: job for key, job in jobs.items() if key[:2] == (room, anchor)}
        schedule = [(date["visit"], opened) for date, opened in zip(ep["names"][0]["dates"], ep["opened"])]
        active = consume(schedule, own_jobs, paid, close_on_gone=False, reissue=False)
        terminal = consume(schedule, own_jobs, paid, close_on_gone=True, reissue=False)
        renewed_terminal = consume(schedule, own_jobs, paid, close_on_gone=True, reissue=True)
        renewed_active = consume(schedule, own_jobs, paid, close_on_gone=False, reissue=True)
        assert renewed_active == renewed_terminal == active
        assert not terminal
        for key, job in own_jobs.items():
            first = next((r["visit"] for r in job["future"] if r["acquired"]), None)
            assert active.get(key, (None,))[0] == first
        delivered += len(active)
        closed += len(terminal)
        reissued += len(renewed_terminal)
    controls = dict(open_subscriber_callbacks=delivered, closed_subscriber_callbacks=closed,
                    both_reissued_callbacks_each=reissued, both_reissued_callback_differences=0,
                    incremental_archive_purchases=0)
    return jobs, dict(subscriber_controls=controls,source_archive_md5=MD5, sampled_source_masks=nfiles,
                      frozen_traces_sha256=digest(trace), input_observations_sha256=digest(observations),
                      h2_full_prefix_equal=len(episodes), h3_full_prefix_equal=len(record["H3/shared/2/dormant"]),
                      paid_bundle_and_byte_ledger=dict(sorted(costs.items())),
                      paid_schedules_sha256=hashlib.sha256(json.dumps(sorted(surface_ledger)).encode()).hexdigest())


def finite_nonnegative(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Costs must be finite and nonnegative")
    return value


def tariff(item, n):
    if set(item) != {"W", "M", "B", "h"}:
        raise ValueError("Each tariff requires W, M, B and h")
    h = item["h"]
    if isinstance(h, list):
        if len(h) < n:
            raise ValueError("Holding schedule must cover the observed horizon")
        holding = sum(finite_nonnegative(v) for v in h[:n])
    else:
        holding = n * finite_nonnegative(h)
    return *(finite_nonnegative(item[k]) for k in ("W","M","B")), holding


def response(jobs, k, tariffs=None):
    counts = Counter()
    hist = Counter()
    ceilings = Counter()
    lower = upper = 0
    for key, job in jobs.items():
        future = job["future"] if k is None else job["future"][:k]
        seen = next((i for i, r in enumerate(future, 1) if r["acquired"]), None)
        possible = next((i for i, r in enumerate(future, 1) if r["ceiling"]), None)
        floor = any(r["room_witness"] for r in future)
        units = seen if seen is not None else len(future)
        counts["tickets"] += 1
        counts["known_due_present"] += job["due_witness"]
        counts["complete_horizon"] += int(k is None or len(future) == k)
        counts["zero_later_visit"] += int(not future)
        counts["notified"] += int(seen is not None)
        counts["completed_before_boundary_or_full_horizon"] += int(seen is not None or k is not None and len(future) == k)
        counts["not_notified_scope_positive"] += int(seen is None and possible is not None)
        counts["not_notified_room_positive"] += int(seen is None and floor)
        counts["sum_waited_patrols"] += units
        counts["unadjudicated_due_later_notified"] += int(seen is not None and not job["due_witness"])
        if seen is not None:
            hist[seen] += 1
        if possible is not None:
            ceilings[possible] += 1
        if tariffs:
            w, m, b, hold = tariff(tariffs["|".join(map(str,key))], units)
            fixed = -m - hold + b * int(seen is not None)
            lower += w * job["due_witness"] + fixed
            upper += w + fixed
    out = dict(counts=dict(sorted(counts.items())), first_acquired_notifications_by_ordinal=dict(sorted(hist.items())),
               first_any_above_floor_witness_by_ordinal=dict(sorted(ceilings.items())))
    if tariffs:
        out["sharp_saving_interval"] = [lower,upper]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("archive","observations","trace","output"):
        ap.add_argument(field, type=Path)
    ap.add_argument("--tariffs", type=Path, help="JSON mapping every room|anchor|name|due key to W,M,B,h")
    ap.add_argument("--ticket-manifest", type=Path, help="Optional private per-ticket facts for task-specific prices")
    a = ap.parse_args()
    jobs, checks = load_jobs(a.archive, a.observations, a.trace)
    if a.ticket_manifest:
        payload = {"|".join(map(str,k)):v for k,v in sorted(jobs.items())}
        a.ticket_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n")
    tariffs = json.loads(a.tariffs.read_bytes()) if a.tariffs else None
    if tariffs is not None and set(tariffs) != {"|".join(map(str,k)) for k in jobs}:
        raise ValueError("Tariff schedule must cover exactly all 31 changed orders")
    earliest = {}
    for key in sorted(jobs, key=lambda x:(x[3],x[1])):
        earliest.setdefault((key[0],key[2]),key)
    slices = {"all":jobs, "earliest_changed_per_room_name":{key:jobs[key] for key in earliest.values()}}
    horizons = {}
    for group, sample in slices.items():
        horizons[group] = {}
        for k in (1,2,None):
            horizon = str(k) if k else "recording_end"
            row = response(sample,k,tariffs)
            if k is not None:
                eligible = {key:j for key,j in sample.items() if len(j["future"]) >= k}
                row["complete_case"] = response(eligible,k,tariffs)
            horizons[group][horizon] = row
    out = dict(source=checks,horizons=horizons)
    a.output.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
