# Do two object sightings need to come from the same frame?

A mobile camera inspected pairs of household objects under two work orders. One accepted separate photographs along the same patrol. The other required a photograph showing both objects together. The task-specific planner had the freedom to choose the next view for each order. A shared-direction planner optimized its first move for both orders and could stop independently and adapt all later actions. A best fixed route for each target pair and source contract, a one-step planner and the compulsory photograph provided further controls.

**The preregistered simultaneous comparison did not pass.** The task-specific planner grounded 4 of 1,152 assigned compound reports. Its 14 additional issued reports failed the independent localized-source criterion. Allowing semantic source requirements to alter the route did not establish a deployed utility gain.

## Live results

The 12 newly evaluated named reconstructions contain 192 independently seeded navigation starts. Every start received three category pairs, two source contracts and five policies, for 1,152 assigned orders per policy and 5,760 assignments overall. The six resampling families are apartment, FRL apartment, hotel, office, room and HM3D. Office and room identifiers need not describe different buildings. All counts below include the cases in which the initial photo was inadequate and all actions were declined.

| Policy | Assigned | Supported | Unsupported | Deferred | Extra photos | Travel (m) | Mean utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Order-specific lookahead | 1152 | 4 | 14 | 1134 | 131 | 52.90 | -0.01496 |
| Shared first direction | 1152 | 4 | 14 | 1134 | 130 | 52.40 | -0.01490 |
| Best fitted fixed route, adaptive stop | 1152 | 4 | 13 | 1135 | 87 | 35.90 | -0.01201 |
| One-step lookahead | 1152 | 4 | 13 | 1135 | 43 | 19.33 | -0.00996 |
| Compulsory view | 1152 | 4 | 12 | 1136 | 0 | 0.00 | -0.00694 |

Order-specific minus shared-first mean utility was -0.00005 [-0.00031, +0.00000]. Against the fixed-route control it was -0.00294 [-0.00423, -0.00119]. These are simultaneous paired percentile intervals from the preregistered 20,000 draws of six source families. Among issued order-specific compound reports 14/18 (77.8%) were unsupported. 22 assignments bought at least two additional images and 10 used all three.

Switching the contract changed 49/576 complete action sequences. It changed the first decision in 42 pairs, including 41 without two accepted root detections. In the single pair where both policies moved in different first directions, those first endpoints were 0.71 m apart. 41 pairs finished more than 10 cm apart. Of those, 0 grounded both work orders. The paid action counts and actual travel distances in the table include movements blocked by the navigation surface.

The withheld external HM3D scan contributed 96 orders. The planner issued 2, grounded 0, and bought 16 extra photographs. Per-family and per-scene comparisons are retained in results.json, and components.json contains per-category issuance, abstention, localization failure, and all five action-count distributions.

## Where did service become impossible?

After writing the live results, the simulator independently executed all 40 branches and prefixes at each of the 192 starts. Each one of the 7,680 local views was subjected to the same RGB observer and independently supplied instance mask. The table counts assigned compound queries out of 576 per contract. The source column permits perfect use of the published visible-instance annotations. The localized-detector column adds the deployed score threshold and spatial-overlap requirement. The frozen-reader column adds confidence gating and its fixed citation-selection rule; the last column uses the chosen navigation and stopping policy.

| Source eligibility | Mask permits service on a route | Qualified localized detections on a route | Frozen reader can issue a supported proof on a route | Actually supported |
|---|---:|---:|---:|---:|
| Two photos allowed | 205 | 62 | 49 | 2 |
| One common photo | 185 | 35 | 27 | 2 |

Across-photo orders lost 371 to absence of a complete mask witness in the finite horizon, 143 at the accepted detector, 13 at gating or citation selection, and 47 at navigation or stopping. Perfect advance knowledge of which frozen-reader reports would pass could make additional motion unlock 47 orders beyond the first image, worth at most 0.0710 positive-service utility per assigned case after charging the cheapest valid view sequence. The source-only figure is 146 additional orders or 0.2281 per assignment. These oracle figures use unobserved future ground truth and are descriptive.

Same-photo orders lost 391 to absence of a complete mask witness in the finite horizon, 150 at the accepted detector, 8 at gating or citation selection, and 25 at navigation or stopping. Perfect advance knowledge of which frozen-reader reports would pass could make additional motion unlock 25 orders beyond the first image, worth at most 0.0373 positive-service utility per assigned case after charging the cheapest valid view sequence. The source-only figure is 126 additional orders or 0.1971 per assignment. These oracle figures use unobserved future ground truth and are descriptive.

A flat inventory of all 40 alternatives can join evidence from incompatible routes. Two photographed prefixes can occur on a single attempt exactly when one action string is a prefix of the other. An independent enumeration of cumulative per-path label unions produced the same counts.

Author masks span 215/576 target pairs somewhere in the pooled branches, 205 on one legally executable patrol and 185 at one simultaneous exposure. Pooling incompatible choices overcounts 10 pairs. Requiring co-visibility removes another 20.

Qualified localized detections span 77/576 target pairs somewhere in the pooled branches, 62 on one legally executable patrol and 35 at one simultaneous exposure. Pooling incompatible choices overcounts 15 pairs. Requiring co-visibility removes another 27.

One concrete source-mask failure occurs at hm3d:GLAQ4DNUx5U, start 18841005, for chair and sofa. The two sightings lie at prefixes RRR and LLL. No single allowed three-action route covers both.

At frl_apartment_0, start 18831004, chair and tv were separately groundable along the cheapest registered route RFL (1.50 m), at prefixes R and RFL. No single exposure satisfied the joint order. The deployed planner deferred both orders from the initial picture.

Distributed orders deferred 567 complete reports. In 84, at least one individual selected detection already bought met the independently localized support rule and its own calibrated precision exceeded 0.5. Those available partial sightings did not constitute issued compound reports.

Joint orders deferred 567 complete reports. In 83, at least one individual selected detection already bought met the independently localized support rule and its own calibrated precision exceeded 0.5. Those available partial sightings did not constitute issued compound reports.

## Sensors, verification and scope

Each action selected −45°, 0° or +45°, attempted two 0.25 m forward steps on the official navigation mesh and bought the reached view. The policy had access only to the acquired pair of confidence/horizontal-third symbols. A pretrained Faster R-CNN ResNet-50 FPN v2 operated on the new 256×256 RGB image. The native renderer used original measured vertex colors on Replica scans and textured original surfaces on HM3D. The camera moved under Habitat-Sim 0.3.3. Ground truth used an authored visible instance with at least 64 pixels and bounding-box IoU of at least 0.35. A missed or unsupported citation is a failure against that criterion. The experiment provides closed-loop simulation in scans of real interiors; hardware deployment, stair traversal and full-building discovery require separate evidence.

The two labelled Replica calibration scans supplied localization precision. Two unlabelled HM3D scans contributed observation transitions. The 96 independent training roots each contained 40 prefixes. A finite empirical planner priced future source evidence within a three-action horizon. The training precision factorizes across the two citations; errors may co-occur in deployment. A grounded report paid +1, an unsupported issuance −1, and deferral 0 before additional charges of 0.035 per photo and 0.05 per metre. The reporting vocabulary contained positive observed sightings only.

Every one of the 267 live requested prefixes was independently reintegrated. Identical RGB hashes, independent mask hashes, poses, detector symbols and localization flags were observed for respectively 267, 267, 267, 267 and 267. The independent audit reconstructed 1068 purchased per-class checks and 5760 final scores. On 11 Replica test scenes, 43,577/43,584 original ray-hit instance IDs matched the corresponding native mask. The HM3D audit matched 3,972/4,058 labelled rays and 3,930/3,930 front-facing uniformly labelled samples, spanning 88 instances.

The original registration and outputs from an early coordinate import were preserved. Two development poses detected a mismatch between Replica’s source visual/semantic axes and the navigation frame. The corrected training check matched all 4,096 original instance IDs and depths. The original HM3D rendering geometry was separately verified on training data. The correction retained the original planner, prices, categories and analysis, refit from training sources, and assigned entirely new held-out seeds before any original held-out efficacy or actions were read. COORDINATES.md records the basis and chronology. Source-factor failure attribution and branch-pooling diagnostics were specified after seven live scenes, before rendering any unchosen test branch. The primary schedule and paired comparison were preregistered before any test collection.

The public reproduction starts with python reproduce_scanned.py and verifies complete outcomes using anonymized numerical observations. Protocol, source terms, raw-source replay requirements and all per-scene results accompany the release. The complete source geometry and original imagery must be obtained directly from the authors.
