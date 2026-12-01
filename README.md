# Selective semantic commitment in mobile robot patrols

The retained-distinctions study replays a published recurrent controller on 600 original camera-search jobs and 1,930 independent transfer jobs. It measures when a later work order needs an archived view, when delaying a signature improves search, and which observations should enter a mobile robot’s subsequent memory. The bilingual guide includes the source archives, commands and physical-data limits. [Paper and release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v12.0.0) · [Reproduce the study](RETAINED_DISTINCTIONS.md)

A mobile robot can keep the identity of a candidate open while committing to a surface or to its next camera move. Release v11 tests this claim on repeated Toyota HSR surveys, learned search over physical robot camera views, and two-floor Go2 patrols in MuJoCo. It includes cross-home object enrollment, controls that require a complete interpretation, official FAISS baselines, and timed client/server requests. [Paper and release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v11.0.0) · [Results and original-data reproduction](PARTIAL_COMMITMENTS.md)

The v10 studies test when a past clock receipt can be forgotten and when the detail of a real visual memory can be withheld, compressed, or reopened. The same release includes a learned optical control on real HSR scans, 600 named requests at captured camera headings in the Active Vision Dataset, and 45 time-stamped searches in STARBench’s simulated apartments. [Paper](https://github.com/KylinGR/WSRLFU/releases/download/patrol-v10.0.0/unresolved-details.pdf) · [Results, task boundaries and reproduction](EVIDENCE_AND_MEMORY.md)

A two-floor simulated Go2 can leave an archive closed until a work order becomes active if the current observation will still be available then. On records from a real mobile HSR, a single change to which visual match is stored can change which surface the next patrol queries. Release v9 contains the Go2 schedule and uncertainty experiments, the permissioned HSR reader, full comparisons and reproduction commands. [Research results and commands](SEMANTIC_COMMITMENT.md) · [Release and native simulation records](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v9.0.0)

# What can a robot leave unknown until later?

A two-floor robot can defer naming a delivery and still move. Whether it can defer reading its camera history depends on when the observation window closes. In 12 held-out layouts a time-aware controller obtained valid signatures on 55.0% of cases versus 42.5% under free-recourse planning. A cost-aware one-step baseline tied the full planner on this primary condition. The release provides the raw simulated trajectories, the closed-loop deployment of sealed policies, and code to audit real building revisits. [v7 reproduction guide](WHAT_CAN_WAIT.md) · [Version and native observations](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v7.0.1)

The v8 checks test the same patrol against independently authored robust planners and 108 costs/readout settings. Physical tests measure delayed laser evidence and blind HSR object localization. [Results, limitations and commands](ROBOT_EVIDENCE_AUDITS.md)

Three follow-up studies test when a missed observation still supports a narrower statement, how a permanent “gone” entry propagates to later visits, and how two queries share the same uncertain receiver. [v7.1 supplementary evidence and commands](EVIDENCE_SCOPE_SUPPLEMENT.md)

## Which world facts must a robot resolve before it moves?

A robot can keep the contents of a delivery unresolved while moving to obtain a valid receipt. A second kind of information can also stay unresolved: historical records about which views work for which deliveries. The controller reads enough to prove that every admissible completion permits the same next motion, then revisits its model after receiving an actual observation.

* **Two-storey quadruped simulation.** On 96 held-out Go2 jobs the controller opened one of four historical records before moving. It opened a second record only on the 48 blocked views and obtained all 96 qualified receipts. Motion and images matched full-model execution, including all 48 less probable cargoes. When either a side camera or a physical gate test was available, buying both only on the blocked branch increased qualified receipts from 120 to 180 of 240, at a cost of 13.56 additional simulated seconds per job.
* **Two real robot archives.** In 2,904 ANYmal D sensing bookings, correlated historical measurements saved checks but did not change the realized booking compared with either the complete model or an uncertified midpoint. On 479 OpenLORIS station choices with some historical measurements permanently missing, 444 choices had the same prescribed tie-broken action under every completion; 35 required a fallback, including 19 for which plausible completions strictly preferred different stations. The station analysis replays a known recorded itinerary.
* **Camera errors and named household objects.** The [companion studies](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v6.1.0) test false signed readings at full price and dated object questions on real Robot@Home records.
* **Reproduce.** Start with the numerical and raw-data commands in the [reproduction guide](UNFINISHED_WORLD_MODEL.md), [two-inspection certificate](DOOR_RECEIPT_AUDIT.md), and [versioned v6 native archives](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v6.0.0). The [Chinese overview](README.zh-CN.md) describes the same comparisons.

## Looking before the cargo arrives

[中文说明](README.zh-CN.md) · [Versioned v5 code and native simulation archives](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v5.0.0)

A two-storey Go2 can keep cargo identity open while using a view of the empty berth to decide where a later receipt will be possible. The original comparison, its independent confirmation, and the matched optical intervention test different questions.

| Question | Reproduction from repository root | Held-out measurement |
|---|---|---|
| Could the earlier views distinguish the two possible sightlines? | `python reproduce_rgb_alias.py` | Across 60 matched layout pairs, ground and frontal photographs were identical across both shutter states and cargo identities. The paid side view revealed the shutter while cargo remained hidden. Both policies obtained 240/240 valid receipts. Using the image halved descents (240 to 120) and saved 7.83 actual simulation seconds per job, 95% interval 7.79–7.88. |
| Would the robot choose to buy the preview after paying all travel costs? | [Optional image study](studies/rgb_alias_option/REPORT.md) · `python reproduce_rgb_alias_option.py` | An extension on the same 60 layouts added all direct alternatives. Buying the image on 240/240 jobs saved 7.828 simulated seconds over direct descent (adjusted interval 7.757–7.899) at 240/240 valid receipts. Forcing the same step and masking the photo saved −0.006 seconds. |
| Will the reporting requirement change the first physical action? | [Closed-loop work orders](studies/live_contract_choice/REPORT.md) · `python reproduce_live_contract.py` | Forecasts finished directly, signed jobs bought the lateral view in 144/144 matched worlds on 36 fresh layouts. All 144 receipts were supported. Allowing an order-specific first action saved 2.49 equivalent seconds per dispatch, interval 2.41–2.57. |
| What is the option worth in the original three-rack apparatus? | [Original study](BELIEF_REPRODUCE.md) · [Fixed replication](BELIEF_PRECISION_REPRODUCE.md) | The 72-layout initial image-feedback effect was 1.23 equivalent seconds, interval −0.22–2.18. The independent 480-layout estimate was 1.76, 99% interval 1.14–2.23. The latter policy saved travel time and issued ten fewer supported reports. |
| Could a richer front camera already infer the preview? | [Vision and sensor diagnostics](OPTION_REPRODUCE.md) | With a frozen whole-image encoder on the 480 layouts, the optional preview's incremental benefit was 0.063 equivalent seconds. An original PO-UCT implementation and an exact belief planner are included. |
| Can a patrol collect the sources that appear in a reconstructed interior? | [Scanned mobile patrol](SCANNED_REPRODUCE.md) · `python reproduce_scanned.py` | Across 576 paired orders, two targets were visible on 215 pooled action trees, 205 single feasible routes, and 185 single frames. Changing the requirement changed 49 routes, but each of five policies supported only four of 1,152 jobs. |
| How much did the preview buy in physical quadruped records? | [Real ANYmal survey signals](FIELD_RECEIPTS_REPRODUCE.md) | Across 37 physical deployments with 2,904 held-out jobs, 114 paid status queries yielded one additional signed survey measurement. Group-average net utility was slightly lower. The original motor routes are recorded and fixed. |

[Older work-order semantics and temporal evidence releases](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v4.0.0) supply the protocols, fixed data and numerical entry points below.

## Which unknowns should make a patrol robot move?

[中文说明](README.zh-CN.md) · [Immutable v4 release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v4.0.0)

A two-storey simulated quadruped can finish one work order with the current berth unknown, while another order sends it back to inspect that same berth. The v4 release tests an additional case where the evidence disappears, logically equivalent work orders on recorded views, and which reports survive independent verification. From the repository root:

| Experiment | Offline reproduction | Result |
|---|---|---|
| [Transient freight handover](WINDOW_REPRODUCE.md) | `python reproduce_window.py` | Across 320 assigned jobs the Go2 grounded 240 cargo identifications, preserving the initial clearance alone in the other 80. Compared with a hindsight schedule-only rule it saved 6.18 simulated seconds per job at equal supported service. A same-information fitted planner matched it. |
| [Equivalent instructions, selected evidence and report reliability](SEMANTICS_REPRODUCE.md) | `python reproduce_semantics.py` | On 2,178 paired jobs compiled equivalents purchased and cited the same images throughout; a syntax-directed control changed its purchase on 699. New source-sensitive and conditional-risk audits include their negative results. |
| [Physical mobile-camera evidence](HEADROOM_REPRODUCE.md) | `python reproduce_headroom.py` | Of 348 recorded-path jobs, four successive limits were 324 with reference observations, 148 with the actual detector on any legal route, 116 with purchased views, and 116 actually supported reports. |
| [Lighting, texture and camera shift](SHIFT_REPRODUCE.md) | `python reproduce_shift.py` | At quarter lighting, supported service fell from 192 to 12 and no order pair changed its return decision. |

The window and shift studies include optional native RGB and motion archives at the v4 tag. These images are simulated. Robot@Home actions replay physically acquired viewpoints, and ARKitScenes tests use handheld recordings. The earlier two-storey and three-storey studies and their versioned archives are documented below.

## Route-constrained evidence and onboard inspection (v3)

Changing a work order can change which camera image justifies an answer or whether a quadruped must return for another look. Three complementary experiments measure these effects. Each command runs its numerical checks locally after the dependencies in `requirements.txt` are installed.

| Experiment | Run from the repository root | What the results establish |
|---|---|---|
| [Route-feasible visual witnesses](ROUTE_REPRODUCTION.md) | `python reproduce_route_witness.py` | On 379 held-out second ARKitScenes recordings, 13 visits had an unlicensed report and 882 of 2,274 answers were supported. Supported yield increased by 19.31 percentage points against a gate requiring every raw field to be reliable. The arbitrary-subset gate and the route gate issued the same answers at their primary cutoffs. Add `--full-graphs` for the exact graph controls. |
| [View selection on a recorded mobile-robot trajectory](studies/active_vision_patrol/PUBLIC_REPRODUCTION.md) | `python reproduce_active.py` | Changing priority changed the first action in 66 of 174 matched order pairs and the selected endpoint in 30. Both answers were supported in one of those 30 pairs. The preregistered cost comparison did not establish an improvement over the fitted fixed schedule. |
| [Temporal work orders on a simulated Go2](ONBOARD_REPRODUCE.md) | `python reproduce_onboard.py` | Changing the order from “ever occupied” to “ever empty” switched the return decision in 132 of 320 matched freight histories. Each order yielded 316 supported reports from 320 assignments, with four motor failures. Exact inference over the four possible histories matched the selective controller. |

The handheld ARKitScenes and four-camera Robot@Home studies replay recorded visual observations. The onboard Go2 experiment executes camera and locomotion actions in MuJoCo. The visual release contains numerical sufficient statistics. Its optional [drift analysis](studies/reachable_rgb_handover/drift_sensitivity.py) examines sensitivity to a bounded number of changed visits.

## Experiments on changing buildings and real visual evidence

A simulated Go2 keeps its earlier inspection and decides whether the current question needs a return. Across 128 new layouts, selective reinspection answered all 512 pairs of historical and current questions and used 256 return trips. A controller that rechecked every uncertain channel relevant to the requested predicate also answered all 512 and used 320 returns. The cameras in the independent Robot@Home study were mounted on a real mobile robot. ARKitScenes supplies prerecorded handheld observations. The visual experiments measure which acquired frames actually support a reported answer.

| Study | Reproduction |
|---|---|
| [Time-valid Go2 patrol](studies/patrol_freshness/PUBLIC_REPRODUCTION.md) | Run `python reproduce_freshness.py` to fetch the [v2 native traces](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v2.0.0) and replay the independent physical audit. |
| [Report calibration, Robot@Home and initial ARKitScenes](EVIDENCE_REPRODUCE.md) | Run `python reproduce_evidence.py` for the proof tests and both initial real-data evaluations. |
| [Learning to recognize positive and negative evidence](studies/learned_view_evidence/REPORT.md) | Run `python reproduce_learned.py` for the 383-visit blind test and its 2,298 jobs. |
| [Finite-batch risk and service](studies/batch_view_risk/README.md) | Run `python studies/batch_view_risk/evaluate.py` for the retrospective finite-catalog sensitivity. |

The contextual observer supported 951 jobs, including 923 after multiple purchases, and produced unsupported reports on 22/383 visits. The geometric detector-feature observer supported 626 jobs, including 614 after multiple purchases, with 19/383 bad visits. The 5% observed-risk criterion was missed by the first and met by the second. Most supported responses in both experiments were negatives covering all three acquired views. [Visual data sources and numerical release](EVIDENCE_SOURCES.md)


## Run the principal numerical experiments

Use Linux and Python 3.10. For the statistical analyses, NumPy, SciPy and Matplotlib are sufficient. The releases hold separate, checksummed data archives so that cloning the source stays small.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py primary
python reproduce.py primary
python reproduce.py anonymous
```

`fetch.py primary` downloads the first and confirmation cohorts from the original patrol-v1.0.0 GitHub Release, verifies their archive hashes and every contained JSON and trajectory array, and installs them under the original scientific paths. To use a specific release, append `--release-tag TAG`. For already acquired archives, append `--from-directory DIRECTORY`. The anonymous REVERIE comparison runs directly from the small checked-in inputs.

| Question | Source and records | Reproduction |
|---|---|---|
| Does a priority change alter the value of an early look? | [Main cohort and its failed four-direction gate](studies/priority_patrol/REPORT.md), [independent confirmation](studies/priority_confirmation/REPORT.md) | `reproduce.py primary` checks the paired mission costs, original bootstrap, transport telemetry and supported answers from the two 320-layout cohorts. |
| Can these actions drive a simulated robot? | [Frozen plant and controller](studies/priority_patrol/scene.py), [original public dependency](https://github.com/FERBIN12/go2-quadruped-locomotion-mujoco/tree/211d5bff1f5ca371b1876a30d2357873fce7a65b) | With the physics setup below, `reproduce.py physics` re-integrates 96 Go2 missions and rerenders both figures. |
| Can a generic online solver match the rules? | [Three-storey PO-UCT](studies/online_inspection_planner/tower/REPORT.md), [two-floor and noisy models](studies/online_inspection_planner/REPORT.md) | `reproduce.py planner` refits and scores the 432 two-floor/noisy policies and 288 three-floor policies. |
| How do imperfect readings change the result? | [Symbolic and motor comparisons](studies/noisy_location_window/REPORT.md) | `reproduce.py symbolic`, with all three simulation archives installed. |
| Do public observation inventories support the two priority reports? | [REVERIE priority](studies/reverie_priority/REPORT.md), [separate category inventory](studies/reverie_survey/REPORT.md) | `reproduce.py anonymous` reruns two independent analyses from anonymous distance/count arrays. |
| Can evidence be recovered after physical floor returns? | [MIT packet selection](studies/stata_active_receipts/REPORT.md), [sensor sensitivity](studies/stata_return_robustness/REPORT.md) | Use the fixed source hashes and Stata commands below. |
| Did the gated locomotion fallback improve service? | [Development-only negative result](studies/priority_gait_recovery/REPORT.md) | After installing the physics environment, run `python studies/priority_gait_recovery/develop.py` and `python studies/priority_gait_recovery/development_audit.py`. |

## Native Go2 dynamics and figures

```sh
python -m pip install -r requirements-physics.txt
python fetch.py go2
python reproduce.py physics --workers 6
```

The setup retrieves the pinned controller repository directly from its authors, validates the archive and checks the runtime, ONNX model, Go2 geometry and meshes against the hashes fixed by the experiment. The renderer needs a functioning headless EGL backend. The direct scientific scorer and native collector enforce their full original material inventory when all these upstream files are present. A numerical-only entry point checks the original analyzed source and all simulation files and allows absent external graphics/physics assets. It calls the original scoring calculation.

## Extra numerical and online planning studies

```sh
python fetch.py simulation
python reproduce.py symbolic
python fetch.py planner
python -m pip install --no-index --no-deps studies/online_inspection_planner/vendor/*.whl
python reproduce.py planner --workers 6
```

The supplied fetcher retrieves the unmodified Linux CPython 3.10 x86-64 PO-UCT distribution and tqdm from PyPI and verifies their SHA-256 pins. With physics also installed, the two-storey and three-storey live planner checks are available as `python studies/online_inspection_planner/live.py`, `python studies/online_inspection_planner/tower/live.py` and `python studies/online_inspection_planner/tower/live_fullblock.py`. The executable planner is provided by its upstream authors. The measured search times depend on the host.

## MIT Stata and REVERIE source access

The real mobile-base analysis uses 28 public Stata Center pose and lidar files. Its two independent analyzers scan the registered measurements directly. Download the files into your own local directory and verify each against [the exact source manifest](studies/stata_floor_return/sources.json).

```sh
export STATA_RETURN_CACHE="$PWD/.inputs/stata-return"
python studies/stata_floor_return/acquire.py
python reproduce.py stata --stata-dir "$STATA_RETURN_CACHE" --workers 6
```

For REVERIE, the authors' original bounding boxes, graph files, instructions and camera images are obtained from their source when running a source-level audit. The offline analyses need only the anonymous geometry and paid-observation summaries included here. [Priority audit](studies/reverie_priority/REPRODUCE.md) · [Inventory audit](studies/reverie_survey/REPRODUCE.md) · [Source and attribution](THIRD_PARTY.md)

The three data attachments contain only trajectories and event logs generated by our simulators. No source data from another robot dataset is collected inside them. Their precise sizes, SHA-256 hashes and all 2,024 member hashes are recorded in [the simulation data manifest](data_manifest.json).
