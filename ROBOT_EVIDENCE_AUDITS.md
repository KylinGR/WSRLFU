# What can a mobile robot still verify after it moves?

Seven studies extend the two-storey Go2 camera patrol with new numerical controls and readings from real mobile robots. The simulated robot can change its route. The real HSR, Segway, Spot, ANYmal and Go2 readings were collected by the original data providers. Historical-query permissions, readout rules and thresholds are explicit in each protocol. [Earlier native observation archive and core study](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v7.0.1) · [Tagged v8 release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v8.0.0)

## Patrol controllers, prices, and historical calibration

* **Modern planners.** On the primary simulated Go2 task, the authors’ AB-HSVI implementation recovered held-out maximum excess 6.909 under the same regret objective and information rights. With its vanilla worst-total-cost objective, its held-out maximum excess was 11.484. KAPS also gives different results when a selector is allowed to learn the true deployment model. The study executes unchanged author programs and checks their original RockSample and maintenance examples. Each dispatch action in the AB-HSVI adaptation selects a complete physical feedback plan from a compiled finite set. [Original implementations and adaptation](studies/modern_robust_comparator/REPORT.md)
* **Costs and noisy names.** Across 108 fitted cost/camera scenarios, randomization over full feedback plans yielded lower held-out maximum excess than the best fitted deterministic controller in 66, with 42 ties and zero losses. Only 19 of 54 matched clock pairs strictly reversed the preference between early-only and late-only archive access. Twenty-one tied for both schedules, and 14 had an opposite preference in at least one schedule. With the original prices and a 15% class-flip intervention, the optimal robot passed and remained unsigned in every evaluated case. Its mean charged loss was 93.357 and its excess over the informed planner was zero. The independent verifier reconstructs the sensor likelihood for both shutters and separately resolves 324 mixed and 108 integer programs. [Complete price and readout audit](studies/patrol_price_sensitivity/REPORT.md)
* **Earlier calibration.** Exact binomial intervals summarize an imposed stationary history of previous shutter audits. With 64 free calibration pairs, the interval policy reduced maximum delayed-service held-out excess from 6.248 to 0.806. Plug-in estimation reached 0.435. Charging one equivalent second per audit led fitted selection to buy zero of these pre-dispatch pairs. [Calibration study and assumptions](studies/calibration_before_patrol/REPORT.md)

## Physical evidence and its scope

* **Current object reading.** The HSR reader compared current unlabeled RGB point clusters to appearance records from other rooms and one earlier labeled example. It verified 52 of 65 signed locations over 169 work orders. A nearest-old-location comparator verified 19 at the same retrospective number of signatures. The remaining 13 predictions were wrong or unsupported. The test withholds current object annotations until evaluation. [Blind-reader controls and all errors](studies/hsr_visual_witness/REPORT.md)
* **Dormant memory.** On the 70 subsequent shared-work-order queries in the annotated HSR archive, changing the dormant output from “gone” to “unknown” preserves its 30 positive reports and 89 future pooled bundles while removing six same-date contradictions. The proactively checking policy also recovered 30 and used 115 bundles. This replay uses the original source annotations to recognize a name on a purchased surface. [Matched output-only ablation](studies/hsr_dormant_output/REPORT.md)
* **Delayed acquisition.** Of 174 baseline-eligible OpenLORIS office queries, 73 retained complete laser triplets 12 seconds later along the same recorded path. Among these 73, the number with a signed return changed from 54 to eight. Forty-nine lost their sign, three gained one, two changed sign, three kept the same sign and 16 stayed unsigned. The remaining 101 reached the end of the recording. The 73 queries share 14 physical time windows across three visits. [Matched original laser and camera replay](studies/office_timed_receipts/REPORT.md)
* **Alternative paths across floors.** The registered Spot, ANYmal and Go2 screening rules found zero eligible distinct same-direction alternatives with matched start and end areas. The physical recordings establish floor changes. Comparisons of information gain between two eligible hardware routes have a zero denominator in this screen. [Screening protocol, measurements and source prerequisites](studies/crossfloor_recorded_branches/REPORT.md)

## Reproduce the evidence

Use Python 3.10+ and the repository's pinned NumPy and SciPy. All commands run from a fresh checkout in separate work directories. Each mode writes v8_verification.json and preserves the materialized evidence when passed an empty work directory. The analysis reads original data into the chosen cache. The release distributes first-party source, frozen simulation policies and aggregates. OpenLORIS query rows, real coordinates, original recordings, third-party solver code and commercial solver licenses are retrieved or regenerated on the reproducer's machine.

```sh
python3 -m pip install -r requirements.txt 'pillow==12.0.0' 'opencv-python-headless==4.10.0.84'
python3 reproduce_priced_evidence.py patrol --cache ./source-cache --work ./price-results
python3 reproduce_priced_evidence.py hsr --cache ./source-cache --work ./hsr-results
python3 reproduce_priced_evidence.py receipts --cache ./source-cache --work ./office-results
```

The patrol command obtains the 12,478,607-byte simulation archive attached to v7.0.1 and verifies all 2,570 member hashes. The HSR mode fetches the original 1.05 GB ObChange.zip, checks its publisher MD5, rebuilds every blind-reader and annotated-memory control locally, and compares the new aggregates. A predownloaded copy can be passed with `--obchange-zip`. The timed-receipt command rebuilds the OpenLORIS registered-station and depth references if needed, fetches additional author-supplied laser chunks and generates office-timed-receipts.pdf from the verified aggregate. A previous v7 native OpenLORIS cache can be reused directly. [ObChange publisher](https://doi.org/10.48436/y3ggy-hxp10) · [OpenLORIS-Scene original access terms](https://github.com/lifelong-robotic-vision/OpenLORIS-Scene/blob/master/download.md)

The solver comparison needs bash, git, uv, network access to the authors' pinned public repositories, and a usable Gurobi environment for AB-HSVI. Its script uses isolated Python 3.10 and 3.13 environments. The original programs are downloaded from their authors. KAPS's direct-history computation can hit the registered secondary time limit, which is retained as an unresolved resource-limited case. The separate Go2 price sweep and exact sequence benchmarks use SciPy HiGHS. [Authors' solver reproduction and scope](studies/modern_robust_comparator/REPORT.md)

```sh
python3 reproduce_priced_evidence.py solvers --cache ./source-cache --work ./external-solver-results
```

Install h5py, Zarr v2 and numcodecs for the multi-floor physical screen. The source program validates each native archive against its provider hash and has optional flags for existing GrandTour, M3ED, QuadSLAM and MIT Stata caches. It writes regenerated screening, native and odometry exhibits under the persistent cache. [Original-provider instructions and attribution](studies/crossfloor_recorded_branches/PROVIDERS.md)

```sh
python3 -m pip install 'h5py>=3,<4' 'zarr>=2.16,<3' 'numcodecs<0.16'
python3 reproduce_priced_evidence.py crossfloor --cache ./source-cache --work ./real-floor-screen
sha256sum -c ROBOT_EVIDENCE_FILES.sha256
```
