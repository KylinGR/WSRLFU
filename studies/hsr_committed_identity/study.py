"""Replay independently signed, selectively written, and mutually consistent object identities."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hsr_closed_loop_reader"))
from broker import NativeBroker
from replay import population

MODES = ("scope", "fresh", "confidence_write", "conflict_write", "exclusive")


def same_proposal(pick):
    return pick["plane"], pick["local"]


def resolve_claims(choices, taken):
    by_proposal = defaultdict(list)
    for name, (pick, _) in choices.items():
        by_proposal[same_proposal(pick)].append((pick["confidence"], name))
    return {min(names)[1] for proposal, names in by_proposal.items() if proposal not in taken}


def replay(room, old, cards, route, reader, cuts, threshold, provider, mode):
    cards = {c["name"]: c for c in cards}
    current = cards.copy()
    original = {n: [old, c["plane"], -1] for n, c in cards.items()}
    sources = original.copy()
    names = sorted(cards)
    dates = []
    for lag in (1, 2, 3):
        visit = old + lag
        day = provider.day(room, visit)
        priority = {n: sorted(route, key=lambda p: (np.linalg.norm(route[p] - route[sources[n][1]]), p)) for n in names}
        rows = {n: dict(active=True, prior_plane=sources[n][1], route_source=sources[n],
                        source=sources[n], asked=[], answer="open", pick=None, how=None, wrote=False) for n in names}
        accepted = {}
        taken = set()
        for _ in range(1 if lag == 1 else 2):
            request = {}
            for n in names:
                if n in accepted:
                    continue
                p = next((p for p in priority[n] if p not in day.spent), None)
                if p is not None:
                    request[n] = p
                    rows[n]["asked"].append(p)
            if not request:
                break
            day.purchase(request)
            choices = {}
            for n in names:
                if n not in accepted:
                    choice = reader.pick(day.cache, room, visit, current[n], cuts[threshold])
                    if choice:
                        choices[n] = choice
            winners = resolve_claims(choices, taken) if mode == "exclusive" else set(choices)
            for n in sorted(winners):
                pick, accepted[n] = choices[n]
                taken.add(same_proposal(pick))
                rows[n].update(answer="current", pick=pick, how="own" if request.get(n) == pick["plane"] else "peer")
        counts = Counter(same_proposal(r["pick"]) for r in rows.values() if r["pick"] is not None)
        for n, row in rows.items():
            pick = row["pick"]
            if pick is not None:
                contested = counts[same_proposal(pick)] > 1
                allow = mode != "fresh"
                if mode == "confidence_write":
                    allow = cuts["0.9"] is not None and pick["confidence"] <= cuts["0.9"]
                if mode == "conflict_write":
                    allow = not contested
                if allow:
                    current[n] = accepted[n]
                    sources[n] = [visit, pick["plane"], pick["local"]]
                    row["wrote"] = True
            row["next_source"] = sources[n]
            row["next_route_source"] = sources[n]
        dates.append(dict(visit=visit, lag=lag, opened=sorted(day.spent), table_bytes=day.table_bytes,
                          pcd_bytes=sum(day.spent.values()), rounds=day.rounds, rows=rows))
    return dict(room=room, old=old, names=names, dates=dates)


def acquire(args):
    prior = json.loads(gzip.decompress(args.prior.read_bytes()))["runs"]
    provider = NativeBroker(args.work, args.geometry)
    episodes = {}
    equal = 0
    for room, old, cards, route, reader, cuts in population(args.visual, args.work):
        for threshold in ("0.8", "0.9"):
            for mode in MODES:
                key = f"{threshold}|{mode}|{room}|{old}"
                episode = replay(room, old, cards, route, reader, cuts, threshold, provider, mode)
                episodes[key] = episode
                if mode in ("scope", "fresh") or (threshold == "0.9" and mode == "confidence_write"):
                    ref = mode if mode in ("scope", "fresh") else "scope"
                    assert episode == prior[f"{threshold}|{ref}|{room}|{old}"], key
                    equal += 1
    assert len(episodes) == 110 and equal == 55
    sealed = gzip.compress(json.dumps(episodes, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    args.trace.write_bytes(sealed)
    print(f"{len(episodes)} trajectories; {equal} exact reproduction checks; {provider.read_count} source reads; sha256 {hashlib.sha256(sealed).hexdigest()}")


def evaluate(args):
    from score import Scorer, signature
    adjudicator = Scorer(args.visual)
    episodes = json.loads(gzip.decompress(args.trace.read_bytes()))
    result = {}
    for key, ep in episodes.items():
        q, mode, room, old = key.split("|")
        ref = episodes[f"{q}|scope|{room}|{old}"]
        out = result.setdefault(f"{q}/{mode}", {s: defaultdict(Counter) for s in ("all", "room", "date")})
        for day, other in zip(ep["dates"], ref["dates"]):
            counts = Counter()
            counts["surfaces"] = len(day["opened"])
            counts["pcd_bytes"] = day["pcd_bytes"]
            counts["changed_pooled_set"] += set(day["opened"]) != set(other["opened"])
            picks = Counter(same_proposal(row["pick"]) for row in day["rows"].values() if row["pick"] is not None)
            counts["contested_proposals"] = sum(v > 1 for v in picks.values())
            counts["excess_claims"] = sum(v - 1 for v in picks.values())
            for name, row in day["rows"].items():
                orig = other["rows"][name]
                actual = adjudicator.adjudicate(room, day["visit"], name, row)[0]
                reference = adjudicator.adjudicate(room, day["visit"], name, orig)[0]
                counts[actual] += 1
                counts["jobs"] += 1
                counts["signed"] += row["pick"] is not None
                counts["updates"] += row["wrote"]
                counts["changed_first_request"] += row["asked"][:1] != orig["asked"][:1]
                counts["gained_correct"] += actual == "correct" and reference != "correct"
                counts["lost_correct"] += actual != "correct" and reference == "correct"
                counts["gained_wrong_name"] += actual == "different_name" and reference != "different_name"
                counts["lost_wrong_name"] += actual != "different_name" and reference == "different_name"
                counts["changed_signature"] += signature(row) != signature(orig)
            period = "prefix" if day["lag"] == 1 else "followup"
            out["all"][period].update(counts)
            out["room"][f"{period}/{room}"].update(counts)
            out["date"][f"{period}/{room}/{day['visit']}"].update(counts)
    summary = dict(trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(), policies=result)
    args.out.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    for key, group in sorted(result.items()):
        c = group["all"]["followup"]
        print(key, *(f"{s}={c[s]}" for s in ("correct", "different_name", "unsupported", "signed", "surfaces", "excess_claims", "gained_correct", "lost_correct")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("acquire")
    a.set_defaults(run=acquire)
    for field in ("work", "visual", "geometry", "prior", "trace"):
        a.add_argument(field, type=Path)
    a = sub.add_parser("evaluate")
    a.set_defaults(run=evaluate)
    for field in ("trace", "visual", "out"):
        a.add_argument(field, type=Path)
    args = p.parse_args()
    args.run(args)
