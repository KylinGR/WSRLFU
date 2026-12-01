# How a “gone” entry can suppress later evidence on a real robot’s revisit

A Toyota HSR surveyed five indoor locations on 26 dated visits. We replayed later localization requests for names already observed on a prior visit, using only the supports actually surveyed. A table query opens the corresponding reconstructed point cloud and its annotation. Replaying a query changes the evidence available to the memory policy; the physical robot had already traveled its route. Later reports identify a name present in a dated annotation. The study does not track continuous physical occupancy or the identity of an individual instance across visits. [ObChange dataset](https://doi.org/10.48436/y3ggy-hxp10)

**One miss can lead to two distinct mistakes.** Of the 169 earlier adjacent-visit work orders, 88 had an initial lookup followed by two more recorded visits in the same room. On the first lookup, 49 names were missing from the nearest support. Exhausting the *same visit* would have found 22 on another support, directly contradicting an initial claim of room-wide disappearance. The other 27 lacked any qualifying room observation on that date. Eighteen of these 27 were observed by name on a later visit. That later observation justifies a new location on its own date. Where those names were on the earlier date remains open.

If the single negative becomes a permanent entry and later requests return “gone” without rechecking, 61 of its 98 future answers conflict with an actual same-date name observation somewhere in the recorded room. For the remaining 37 future answers the available evidence cannot adjudicate disappearance. These 98 requests arise from 49 origins across 42 distinct room/name combinations and 94 distinct future room/name/date combinations. They are correlated replay queries, not independent trials. Selecting just the earliest eligible origin per room/name **before** filtering the initial misses left 36 misses and 72 later requests. Same-date observations contradicted 42 subsequent “gone” answers in that sensitivity.

**A concise memory can match the full history, and proactive rechecking can cost more than it returns.** With the target allowed two active support reads per future visit, keeping its location open recovered 24 of the 98 requested current locations, from 17 of the 49 initial misses. Ten recoveries came on the first later date, fourteen on the second. This took 180 target-specific read attempts. Starting each date afresh from the original support also recovered 24, using 182 target reads. A one-visit negative expiry and a full-coordinate history that ranked by last observed support made exactly the same decisions and queries as the scoped policy. Giving full history a different geometric ranking by the last exact XY produced 23 reports. With unlimited reads every active policy recovered all 61 current names observable in the later recordings. None supplied a position for the unobserved names.

## Multiple work orders can share an acquired surface

The shared policy earns all eligible names on each surface it opens. With a single nearest support requested by each origin, 88 nominal first requests pooled to 38 distinct support bundles across the cohort replays. This left 35 names still unresolved, instead of 49 under isolated lookup. These 35 origins supplied 70 later requests, 37 of which had a qualifying same-name observation. All arms service the prefix-positive peer names and get identical future per-name request caps. The dormant policy initiates no search for a missed name but accepts a matching observation bought for another work order, then resumes tracking it. The strict terminal policy ignores such evidence. Replaying the selected surfaces changes no physical visit.

| Shared patrol, cap two per target/date | Subsequent current reports on 70 matched requests | Later terminal “gone” contradicted by current observations | Future pooled bundles for all work | Future compressed MB |
|---|---:|---:|---:|---:|
| Permanently gone | 0 | 37 | 84 | 583.02 |
| Dormant, accept incidental evidence | 30 | 6 | 89 | 604.67 |
| Scoped pending, proactively query | 30 | 0 | 115 | 749.51 |
| Recheck each visit from original support | 31 | 0 | 114 | 749.04 |
| Retain full history, rank by last support | 30 | 0 | 115 | 749.51 |
| Retain full history, rank by exact XY | 32 | 0 | 132 | 845.32 |

The dormant and proactive policies signed the same 30 individual later requests. Twenty-three dormant tickets were revived by a peer’s receipt while still inactive. They can remain inactive while returning “unresolved” to avoid the remaining six contradicted negative outputs; this relabeling leaves their sensor access and 30 signed positives unchanged. This last observation is an accounting consequence of the saved trace, not an additional fitted policy. With unlimited per-target reads the active policy recovered 37/70 and the dormant one 33/70. Thus allocating a target's own inspection budget and deciding what its unobserved memory means can be evaluated separately. Counts of bundles are summed across origin-window replays, with sharing inside each dated query cohort. When pooling all identical files across these overlapping windows as a storage lower bound, prefix plus future use comprised 104 bundles for proactive and 91 for dormant. Historical indexing is common to the controllers; the original full set of 152 archive bundles occupied 860,956,971 compressed bytes. No read count here is a measured second of robot travel.

## Cohort coverage and a third revisit

Each cell below is an origin or future query count under the isolated replay. “Available” means that some qualifying source annotation on that date contained the name. Acquisitions are the pending policy’s reports at cap two.

| Location | Eligible origins | First-surface misses | Later requests | Available later | Acquired later |
|---|---:|---:|---:|---:|---:|
| BigRoom | 38 | 22 | 44 | 33 | 4 |
| Kitchen | 11 | 8 | 16 | 11 | 11 |
| LivingArea | 11 | 10 | 20 | 10 | 6 |
| Office | 10 | 4 | 8 | 1 | 1 |
| SmallRoom | 18 | 5 | 10 | 6 | 2 |

The nested longer horizon retained 44 origins, 26 isolated initial misses and 78 later requests across *three* subsequent visits. Permanent “gone” conflicted with 49 later same-date observations; scoped pending and daily independent search each signed 22 under cap two. In the shared replay 18 initial misses yielded 54 later requests, 31 observable cases and 24 proactive recoveries. Dormant also recovered 24, an independent daily recheck 25 and exact-XY routing 27. These windows overlap those in the two-visit horizon and their counts should not be combined. Room-level results, query caps 1, 2 and unbounded, both horizons, and all common prefix/cost and availability counts are included in public_summary.json.

In one continuous four-visit example a labeled cup was on its original support, had no qualifying same-name witness anywhere in the next survey, appeared on another support at the following visit and again had no witness in the final survey. A memory policy can accept the later positive without inventing a statement about either unobserved date. The full source-side example and identifiers are recoverable locally. [Dataset authors’ description of the HSR surveys](https://doi.org/10.3389/frobt.2022.828732)

**Reproduction.** Start from the publisher-validated ObChange ZIP and the sibling obchange_reopened_positions/extract.py. Generate its observations.json with that extractor. From this directory run the commands below. The original protocol, its pre-run cost correction, and the execution commitments for the new controller are hash-locked. The raw-source verifier decodes the original per-point label eligibility independently and cross-checks all stored dated receipts and per-visit cache/byte totals. Local run.py writes individual decisions as well as aggregate outputs. Only public_summary.json and verification.json contain the releasable aggregate fields.

```sh
sha256sum -c protocol.sha256
sha256sum -c amendment.sha256
sha256sum -c implementation.sha256
python3 run.py
python3 verify.py /path/to/ObChange.zip
```
