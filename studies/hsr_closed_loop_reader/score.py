"""Post-seal scoring of purchased HSR observations and single-write counterfactuals."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hsr_visual_witness"))
from verification import Evaluator


SLICES = ("all", "prefix_unresolved", "annotation_prefix_miss")
LABELS = ("correct", "different_name", "unsupported", "gone_refuted",
          "gone_unadjudicated", "unknown_witnessed", "unknown_unwitnessed")


def load_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(row):
    if row["pick"] is None:
        return (row["answer"],)
    pick = row["pick"]
    return (row["answer"], int(pick["plane"]), int(pick["local"]))


class Scorer:
    def __init__(self, visual):
        self.proposals = visual / "candidates"
        rooms = [f.stem for f in (visual / "library").glob("*.json")]
        self.evaluator = Evaluator(visual / "evaluation", self.proposals, rooms)

    @lru_cache(maxsize=None)
    def scene(self, room, visit):
        names, matches, _ = self.evaluator.scene(room, visit)
        with np.load(self.proposals / room / f"scene{visit}.npz", allow_pickle=False) as archive:
            planes = archive["plane"]
            centers = archive["center"]
        local_to_global = {int(plane): np.flatnonzero(planes == plane) for plane in np.unique(planes)}
        return names, matches, local_to_global, centers

    def matching_names(self, room, visit, row):
        if row["pick"] is None:
            return set()
        _, matches, indices, _ = self.scene(room, visit)
        pick = row["pick"]
        return matches[indices[int(pick["plane"])][int(pick["local"])]]

    def adjudicate(self, room, visit, name, row):
        names, matches, indices, centers = self.scene(room, visit)
        witnessed = name in names
        pick = row["pick"]
        if pick is None:
            if row["answer"] == "gone":
                return ("gone_refuted" if witnessed else "gone_unadjudicated"), witnessed
            assert row["answer"] == "open"
            return ("unknown_witnessed" if witnessed else "unknown_unwitnessed"), witnessed
        assert row["answer"] == "current"
        plane, local = int(pick["plane"]), int(pick["local"])
        assert 0 <= local < len(indices[plane])
        index = indices[plane][local]
        np.testing.assert_allclose(pick["xy"], centers[index], rtol=0, atol=1e-8)
        if name in matches[index]:
            return "correct", witnessed
        return ("different_name" if matches[index] else "unsupported"), witnessed


def old_cohort(trace):
    episodes = load_gzip(trace)["H2/shared/2/dormant"]
    origins = {(ep["room"], ep["anchor"], ns["name"]): ns["target"]
               for ep in episodes for ns in ep["names"]}
    assert len(origins) == 88 and sum(origins.values()) == 35
    return origins


def key(episode):
    return episode["room"], episode["old"]


def subsets(name, unresolved, annotated):
    keys = ["all"]
    if name in unresolved:
        keys.append("prefix_unresolved")
    if name in annotated:
        keys.append("annotation_prefix_miss")
    return keys


def summarize_policies(episodes, scorer, old, common):
    future = {s: Counter() for s in SLICES}
    by_room = defaultdict(lambda: {s: Counter() for s in SLICES})
    by_lag = defaultdict(lambda: {s: Counter() for s in SLICES})
    origin_counts = Counter()
    unique_room_names = defaultdict(set)
    unique_followups = defaultdict(set)
    costs = defaultdict(Counter)
    pcd_sizes = defaultdict(dict)
    table_sizes = defaultdict(dict)
    prefix = Counter()
    collisions = Counter()
    provenance = defaultdict(lambda: defaultdict(Counter))
    for ep in episodes:
        room, anchor = key(ep)
        pref = ep["dates"][0]["rows"]
        unresolved = {name for name in ep["names"] if pref[name]["pick"] is None}
        assert unresolved == common[(room,anchor)]
        annotated = {n for n in ep["names"] if old[room, anchor, n]}
        for name in ep["names"]:
            for s in subsets(name, unresolved, annotated):
                origin_counts[s] += 1
                unique_room_names[s].add((room,name))
        receipts = {}
        for date in ep["dates"]:
            lag, visit = date["lag"], date["visit"]
            period = "prefix" if lag == 1 else "future"
            record = costs[period]
            record.update(visit_windows=1, table_compressed_bytes=date["table_bytes"],
                          pcd_compressed_bytes=date["pcd_bytes"])
            actual = [(int(x["plane"]), int(x["pcd_bytes"])) for r in date["rounds"]
                      for x in r["actual"] if x["pcd_sha256"] is not None]
            for r in date["rounds"]:
                assert sorted(r["grants"]) == sorted(x["plane"] for x in r["actual"])
            grants = [int(p) for r in date["rounds"] for p in r["grants"]]
            assert len(grants) == len(set(grants)) and set(grants) == set(date["opened"])
            assert sum(v for _,v in actual) == date["pcd_bytes"]
            for r in date["rounds"]:
                record["named_request_attempts"] += len(r["requests"])
                record["global_survey_requests"] += len(r.get("survey", []))
                record["total_requested_accesses"] += len(r["requests"]) + len(r.get("survey", []))
            record["pooled_grants"] += len(grants)
            record["successful_pcd_reads"] += len(actual)
            record["missing_pcd_files"] += len(grants) - len(actual)
            for p, n in actual:
                for window in (period, "prefix_and_future"):
                    files = pcd_sizes[window]
                    file = (room, visit, p)
                    assert file not in files or files[file] == n
                    files[file] = n
            if date["table_bytes"]:
                for window in (period, "prefix_and_future"):
                    files = table_sizes[window]
                    assert (room, visit) not in files or files[room,visit] == date["table_bytes"]
                    files[room, visit] = date["table_bytes"]
            groups = defaultdict(list)
            for name,row in date["rows"].items():
                label, seen = scorer.adjudicate(room,visit,name,row)
                if row["pick"] is not None:
                    plane, local = signature(row)[1:]
                    assert plane in set(date["opened"])
                    groups[(plane,local)].append((name,label))
                    receipts[name, visit, plane, local] = label
                if lag == 1:
                    prefix[label] += 1
                    prefix["jobs"] += 1
                    prefix["current_witnessed"] += int(seen)
                    continue
                for channel in ("source","route_source"):
                    src = row[channel]
                    source_status = ("dated_dispatch" if src[0] == anchor and src[2] == -1
                                     else receipts[(name,*src)])
                    pc = provenance[channel][source_status]
                    pc["future_outputs"] += 1
                    pc[label] += 1
                    pc["target_requests"] += len(row["asked"])
                for s in subsets(name,unresolved,annotated):
                    unique_followups[s].add((room,visit,name))
                    for counts in (future[s], by_room[room][s], by_lag[str(lag)][s]):
                        counts["jobs"] += 1
                        counts[label] += 1
                        counts["current_witnessed"] += int(seen)
                        counts["signed"] += int(row["pick"] is not None)
                        counts["signed_current_unwitnessed"] += int(not seen and row["pick"] is not None)
                        counts["target_requests"] += len(row["asked"])
                        if row["pick"] is not None:
                            counts["signed_from_"+str(row["how"])] += 1
                            counts["signed_while_dormant"] += int(not row["active"])
            for claimants in groups.values():
                if len(claimants) > 1:
                    collisions[period+"_proposals"] += 1
                    collisions[period+"_signatures"] += len(claimants)
                    collisions[period+"_correct"] += sum(label=="correct" for _,label in claimants)
    assert (origin_counts["all"], future["all"]["current_witnessed"]) == (88,114)
    assert (origin_counts["annotation_prefix_miss"], future["annotation_prefix_miss"]["current_witnessed"]) == (35,37)
    for s,counts in future.items():
        assert counts["jobs"] == 2*origin_counts[s]
        assert counts["jobs"] == sum(counts[k] for k in LABELS)
    return dict(origins=origin_counts, distinct_room_names={s:len(unique_room_names[s]) for s in SLICES},
                distinct_room_name_dates={s:len(unique_followups[s]) for s in SLICES},
                common_prefix=prefix, future=future,
                future_by_room=by_room, future_by_lag=by_lag,
                whole_cohort_costs=costs, full_union={k:{
                    "distinct_pcd":len(pcd_sizes[k]), "pcd_compressed_bytes":sum(pcd_sizes[k].values()),
                    "distinct_table":len(table_sizes[k]), "table_compressed_bytes":sum(table_sizes[k].values())}
                    for k in ("prefix", "future", "prefix_and_future")},
                collisions=collisions, future_from_recorded_memory=provenance)


def pairs(episodes, comparator, scorer, common, old):
    counts = {s:Counter() for s in SLICES}
    for base in episodes:
        room, anchor = key(base)
        alt = comparator[room,anchor]
        unresolved = common[room,anchor]
        annotated = {n for n in base["names"] if old[room,anchor,n]}
        for a,b in zip(base["dates"][1:],alt["dates"][1:]):
            for name,row in a["rows"].items():
                other = b["rows"][name]
                s1,_ = scorer.adjudicate(room,a["visit"],name,row)
                s2,_ = scorer.adjudicate(room,b["visit"],name,other)
                for s in subsets(name,unresolved,annotated):
                    c = counts[s]
                    c["jobs"] += 1
                    c["same_output_and_candidate"] += int(signature(row)==signature(other))
                    c["scope_only_correct"] += int(s1=="correct" and s2!="correct")
                    c["comparator_only_correct"] += int(s2=="correct" and s1!="correct")
                    c["both_correct"] += int(s1==s2=="correct")
                    c["changed_first_target_request"] += int(row["asked"][:1] != other["asked"][:1])
    return counts


def intervention_scores(runs, interventions, scorer):
    stratified = defaultdict(Counter)
    selected = set()
    for item in interventions:
        base = runs[item["baseline"]]
        altered = item["episode"]
        room, old = key(base)
        assert key(altered) == (room,old)
        lag, name = item["lag"], item["name"]
        at_write = base["dates"][lag-1]
        original = at_write["rows"][name]
        later = altered["dates"][lag-1]["rows"][name]
        assert signature(original) == signature(later) and original["wrote"] and not later["wrote"]
        observed,_ = scorer.adjudicate(room, at_write["visit"], name, original)
        wrong_names = scorer.matching_names(room,at_write["visit"],original) if observed=="different_name" else set()
        event = (room,old,lag,name)
        assert event not in selected
        selected.add(event)
        local = Counter(writes=1)
        effects = Counter()
        for dt,(a,b) in enumerate(zip(base["dates"][lag:],altered["dates"][lag:])):
            target = a["rows"][name]
            twin = b["rows"][name]
            first = target["asked"][:1] != twin["asked"][:1]
            if dt==0:
                local["next_first_target_request_changed"] += first
                local["next_target_priority_plane_changed"] += target["prior_plane"] != twin["prior_plane"]
                local["next_target_route_source_changed"] += target["route_source"] != twin["route_source"]
                local["next_pooled_surface_set_changed"] += set(a["opened"]) != set(b["opened"])
                local["next_target_signature_changed"] += signature(target)!=signature(twin)
                local["next_target_memory_source_changed"] += target["source"] != twin["source"]
            local["suffix_target_dates"] += 1
            effects["first_request"] += first
            effects["pooled_set"] += set(a["opened"]) != set(b["opened"])
            effects["target_signature"] += signature(target) != signature(twin)
            local["suffix_pooled_reads_original_minus_suppressed"] += len(a["opened"])-len(b["opened"])
            for other,row in a["rows"].items():
                alternative = b["rows"][other]
                orig_label,_ = scorer.adjudicate(room, a["visit"], other, row)
                alt_label,_ = scorer.adjudicate(room, b["visit"], other, alternative)
                typ = "target" if other == name else "peer"
                local["suffix_"+typ+"_outputs"] += 1
                local["suffix_"+typ+"_original_only_correct"] += int(orig_label=="correct" and alt_label!="correct")
                local["suffix_"+typ+"_suppressed_only_correct"] += int(alt_label=="correct" and orig_label!="correct")
                local["suffix_"+typ+"_original_only_signed"] += int(row["pick"] is not None and alternative["pick"] is None)
                local["suffix_"+typ+"_suppressed_only_signed"] += int(row["pick"] is None and alternative["pick"] is not None)
                effects[typ+"_correctness"] += (orig_label=="correct") != (alt_label=="correct")
                effects["cohort_signature"] += signature(row) != signature(alternative)
                if other == name:
                    local["suffix_target_transition_"+orig_label+"_to_"+alt_label] += 1
                    if dt==0:
                        local["next_target_transition_"+orig_label+"_to_"+alt_label] += 1
                    if wrong_names:
                        left = bool(wrong_names & scorer.matching_names(room,a["visit"],row))
                        right = bool(wrong_names & scorer.matching_names(room,b["visit"],alternative))
                        category = ("both" if left and right else "original_only" if left else
                                    "suppressed_only" if right else "neither")
                        local["suffix_repeated_original_wrong_name_"+category] += 1
                        if dt==0:
                            local["next_repeated_original_wrong_name_"+category] += 1
                if other == name and dt==0:
                    local["next_target_original_only_correct"] += int(orig_label=="correct" and alt_label!="correct")
                    local["next_target_suppressed_only_correct"] += int(alt_label=="correct" and orig_label!="correct")
        for k, value in effects.items():
            local["interventions_changing_suffix_"+k] += int(value>0)
        for grouping in ("all",observed):
            stratified[grouping].update(local)
    expected = set()
    for k,ep in runs.items():
        threshold,arm,*_ = k.split("|")
        if threshold!="0.8" or arm!="scope":continue
        for date in ep["dates"][:2]:
            for name,row in date["rows"].items():
                if row["wrote"]:
                    expected.add((*key(ep),date["lag"],name))
    assert expected == selected
    return stratified


def calculate(raw, visual, prior):
    archive = load_gzip(raw)
    runs = archive["runs"]
    old = old_cohort(prior)
    scorer = Scorer(visual)
    by = defaultdict(lambda: defaultdict(list))
    for run_id,ep in runs.items():
        threshold,arm,room,oi = run_id.split("|")
        assert key(ep)==(room,int(oi))
        by[threshold][arm].append(ep)
    output = {}
    for th,arms in by.items():
        baseline = arms["scope"]
        observed_origins = {(*key(e),n) for e in baseline for n in e["names"]}
        assert observed_origins == set(old)
        common = {key(e): {n for n,r in e["dates"][0]["rows"].items() if r["pick"] is None} for e in baseline}
        arm_stats = {}
        comparisons = {}
        for arm,episodes in arms.items():
            assert len(episodes)==len(baseline)==11
            arm_stats[arm] = summarize_policies(episodes,scorer,old,common)
            comparisons[arm] = pairs(baseline,{key(e):e for e in episodes},scorer,common,old)
        output[th] = dict(arms=arm_stats, scope_paired_with=comparisons)
    return dict(thresholds=output, single_write_ablation=intervention_scores(runs, archive["interventions"], scorer),
                source_trace_sha256=sha256(raw), prior_reference_trace_sha256=sha256(prior))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("visual",type=Path)
    p.add_argument("annotation_trace",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(calculate(a.trace,a.visual,a.annotation_trace),sort_keys=True,indent=2)+"\n")
