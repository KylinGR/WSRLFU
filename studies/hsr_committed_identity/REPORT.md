# Does a stricter write filter improve the next patrol?

The 11 real HSR windows generate 88 historical dispatch names and 176 follow-up requests. All modes use the same two-round per-date access budget. Budgets count unique paid support point clouds shared across names on each date; routes were recorded before this experiment. All observations were acquired and trajectories sealed before the separate scorer used the current publisher masks.

| Nominal current cutoff | Cross-date decision | Verified positions | Different identity | Unconfirmed signatures | Paid surfaces | Strictly gained / lost correct vs. full updates |
|---|---|---:|---:|---:|---:|---:|
| 80% | Update after every signed report | 43 | 4 | 6 | 114 | 0 / 0 |
| 80% | Keep using original historical card | 42 | 5 | 4 | 120 | 5 / 6 |
| 80% | Require the existing 90% threshold for a write | 42 | 5 | 4 | 117 | 2 / 3 |
| 80% | Withhold conflicting writes | 43 | 4 | 6 | 114 | 0 / 0 |
| 80% | Resolve conflicts before signing | 43 | 4 | 6 | 114 | 0 / 0 |
| 90% | Full updates | 30 | 2 | 1 | 121 | 0 / 0 |
| 90% | Original historical card | 30 | 2 | 1 | 124 | 2 / 2 |

At the primary reporting cutoff the stricter write rule kept 27 of 39 prefix signatures as map updates. It changed 15 of the 176 follow-up first requests. It did not improve total verified reports or save reads versus full updating. No two different requested names signed the identical dated geometric proposal in a single window at either cutoff. Both exclusivity rules therefore returned the full-update results. Close or overlapping distinct proposals remain possible under the specified definition. Findings are descriptive for five rooms, with dates and names reused across windows.

The program executed 110 policy/window/cutoff combinations and 1,567 native point-cloud reads. All 44 full-update and fresh historical trajectory controls agreed exactly with the previously sealed original study. Eleven higher-confidence write controls at the 90% reporting cutoff also agreed exactly with full updating. The uncompressed logical traces include all purchases, selected candidate identities and retained map sources. Gzip SHA-256 is recorded in results.json. The independent label-free actor and the scoring routine run as separate commands.

After preparing source and feature inputs with the preceding closed-loop reader, run the following commands from the project root.

    python studies/hsr_committed_identity/study.py acquire CLOSED_WORK VISUAL_WORK GEOMETRY CLOSED_WORK/traces.json.gz identity-traces.json.gz
    python studies/hsr_committed_identity/study.py evaluate identity-traces.json.gz VISUAL_WORK results.json

The conclusions describe contingent observed consequences of a memory rule. Stricter confidence and mutual exclusivity supply neither a universal improvement nor a useful trigger for this particular cohort.
