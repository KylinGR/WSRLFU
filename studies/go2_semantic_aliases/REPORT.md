# Identical images, different work orders and a measured simulated descent

In 36 matched simulated missions, a Go2 can sign the correct temporal work order at the balcony while the berth's **current occupancy stays open**. A controller that requires that field to be settled returns downstairs in all 36 for the same supported final answers. In the 36 corresponding missions where the other work order depends on current occupancy, both controllers descend and obtain the answer. [Registered comparison](PROTOCOL.md) · [New native comparator design](CURRENT_FIRST.md) · [Independent original-record check](independent_verification.json)

## What was paired

The simulation poses two binary work orders. The requested state must hold at one or both of two specified viewing times. A positive needs one source-supported witness. A negative needs a supported opposite state at both times. This interpretation concerns the two inspection instants. The robot first obtains a downstairs historical RGB view, rides a lift to the upper level and obtains a balcony RGB view. The work-order controller enumerates possible temporal answers or uses the equivalent binary predicate. If the order remains unresolved and current occupancy is unknown, it can physically return in the simulator, acquire a close-up and finish upstairs. The current-first controller descends whenever current occupancy remains unknown, even when the order already has an answer. The same estimator, imported Go2 gait, robot assets and mesh-aware downstream adjudicator are used. [Open gait controller](https://github.com/FERBIN12/go2-quadruped-locomotion-mujoco) · [Go2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)

Each of 24 held-out layouts supplies both initial berth states, both final berth states and both work-order labels. To test ambiguity, hold the layout and historical state fixed and reverse current state. Both full decoded RGB views, their acquisition timestamps and their 7D base poses must be exactly identical across both current worlds **and** across work-order labels. The simulator evaluator can still read the two physically integrated rail positions to determine the correct answers. Only the two recorded views and the known order enter the high-level dispatch decision. More general sensors that were not available to that decision could distinguish the worlds. A work order asking for the initially observed state is true in both cases. The opposite query changes truth when the hidden current state is exchanged.

| Archived work-order policy | Layout/old-state strata | Strict four-record matches | Distinct matched layouts | Supported at full denominator | Physical returns in simulation |
|---|---:|---:|---:|---:|---:|
| Normal | 48 | 18 | 9 | 192/192 | 48 |
| Checker material | 48 | 17 | 9 | 192/192 | 48 |
| Shifted mount | 48 | 12 | 6 | 192/192 | 40 |
| Quarter lighting | 48 | 17 | 9 | 12/192 | 168 |

These 768 independently integrated original missions were previously archived. The current-first comparator adds 192 newly integrated motor trajectories with the same 192 normal-light assignments. It does not add 192 new world configurations. Exact pixel matches and feature-level aliases have different counts. Under the frozen four-number optical reader alone, the corresponding matches are 24, 24, 20 and 42 of 48 strata. At quarter illumination 180/192 jobs remain unresolved. Among the 17 strict strata, the robot takes the downstairs return on all 68 assignments and none of these reports can be supported.

## Intervention and costs

| Normal-light cohort | Missions for each policy | Work-order returns / current-first returns | Paid images | Supported reports | Mean simulated time saved per mission |
|---|---:|---:|---:|---:|---:|
| All assignments | 192 | 48 / 96 | 432 / 480 | 192 / 192 | 10.45 s |
| Strict matched assignments | 72 | 36 / 72 | 180 / 216 | 72 / 72 | 21.02 s |
| Matched, stable order | 36 | 0 / 36 | 72 / 108 | 36 / 36 | 42.04 s |
| Matched, sensitive order | 36 | 36 / 36 | 108 / 108 | 36 / 36 | 0.00 s |

Across all assignments the two policies spend 7,483.68 and 9,489.60 s of simulated time respectively. Each stable-matched work-order run leaves current occupancy unresolved and signs its temporal answer with native mesh evidence. The 18 matched normal strata include both old states in nine layouts. A descriptive paired bootstrap (20,000 draws of layouts, fixed seed) gave a 95% interval of [6.12,14.77] s for the average saving across the full 24 layouts, [20.74,21.30] across the nine strictly matched layouts and [41.47,42.61] for their stable orders. Within each layout the individual world and work-order assignments are kept together. These are effects on fixed simulated layouts rather than a population estimate for operating campuses.

## How the records were verified

The independent checker starts from local copies restored from both original archives. It opens all 1,840 old PNGs and all 480 new PNGs, calculates decoded pixel hashes, reconstructs all four optical measurements and the frozen sign rule, reconstructs each temporal answer from the possibilities, and checks both the order of purchases and the decision/downstairs motor events. It confirms exact prefix RGB/time/base-pose identity across the 192 current-first versus original matched assignments. All 346,688 samples in the archived work-order trajectories were also read and checked for monotonically increasing time and a full floor change. The new public comparison asset stores all 192 native event logs and the 480 purchased images; dense per-step joint traces from these new runs are not included. The supplied route-comparison aggregates match the independent recount. Source-mesh voting counts are retained from the separate segmentation render during the original integration, and the checker tests their bounds against the reconstructed actual RGB feature channels and the recorded source-geometry pixel totals. [Verification code](independent_check.py) · [Reproduction](REPRODUCE.md)

The Go2 in this experiment is a MuJoCo quadruped, not a campus field deployment. A real inspection needs a dated and independently grounded old observation, an appropriate witness for the named current target when required, verified access to the berth and elevator, and measured travel and sensing costs. In particular, simulator seconds do not establish real robot latency, energy, outdoor visibility or accessibility. The dim-condition failure shows that a return can buy a view without supplying sufficient evidence.
