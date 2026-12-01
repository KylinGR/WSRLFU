# A justified station choice and an independently supported world claim can come apart

In five real OpenLORIS office revisits, we locked 420 scheduled location queries before opening new RealSense depth evaluations. The logged robot actually passed both admissible Hokuyo stations for 174 of these queries. Reading part of the station-calibration history reached exactly the same station as the full reader on all 174, with 2,403 historical lookups versus 4,438. In 34 cases overlapping calibration rows made it possible to certify a station when the separate-bound method could not. The separate method still used its standard fallback in these cases. It made 3,402 lookups and certified 123 choices; the shared comparison certified 157. More certificates need not produce more accurate physical reports.

The independent instrument tests two different claims. Criterion A requires two other robot positions, ≥0.25 m apart horizontally, with agreeing depth-camera signs and no opposite sign during the frozen interval. B additionally requires the independently timed depth image at the selected station to agree. Laser and depth camera share the authors’ external marker-based localization and calibration registration. The task refers to a surface echo or ray through a small world-registered region near laser height. Incorrect cross-instrument agreement may arise through registration error or correlated viewpoints. Opposite signs do not identify which instrument is wrong.

| Method | Historical reads | A confirmed / opposite / unverifiable / withheld | B confirmed / opposite / unverifiable / withheld |
| --- | ---: | --- | --- |
| Full | 4,438 | 45 / 8 / 61 / 60 | 15 / 1 / 98 / 60 |
| Partial | 2,403 | 45 / 8 / 61 / 60 | 15 / 1 / 98 / 60 |
| Separate bounds and fallback | 3,402 | 46 / 8 / 61 / 59 | 15 / 1 / 99 / 59 |
| Midpoint | 0 | 46 / 8 / 61 / 59 | 15 / 1 / 99 / 59 |
| Nearest station | 0 | 46 / 8 / 61 / 59 | 15 / 1 / 99 / 59 |
| Copy prior visit's laser reference | One precomputed dated sign as available | 59 / 5 / 98 / 12 | 18 / 1 / 143 / 12 |
| Copy cyclically misdated laser reference | One precomputed dated sign as available | 20 / 3 / 30 / 121 | 3 / 0 / 50 / 121 |

The partial method issued 44 surface and 70 through reports. Regional depth corroborated nine surface and 36 through reports; it gave the opposite sign on two claimed surface and six claimed through reports. Of all 174 potential target-region judgments, 64 had an independent regional depth sign, 13 contained conflicting depth signs, 29 lacked adequately separated agreeing stations, and 68 had no decisive odd-station depth reading. For the partial method, only 19 cases achieved the dual criterion including the selected view. Among the remaining 155, 110 already lacked a regional judgement and 45 had no decisive selected depth sign. Across all candidate and audit queries, 1,149 target-station measurements were obtained, 1,742 were outside the initial camera view/range, and one left the accepted geometry at the true exposure time.

| Held-out revisit | Scheduled | Actual two-station opportunities | Partial A confirmed / opposite / unverifiable / withheld | Partial B confirmed / opposite / unverifiable / withheld |
| --- | ---: | ---: | --- | --- |
| office1-3 | 84 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| office1-4 | 84 | 5 | 3 / 0 / 2 / 0 | 0 / 0 / 5 / 0 |
| office1-5 | 84 | 83 | 23 / 2 / 25 / 33 | 6 / 0 / 44 / 33 |
| office1-6 | 84 | 79 | 16 / 6 / 33 / 24 | 9 / 1 / 45 / 24 |
| office1-7 | 84 | 7 | 3 / 0 / 1 / 3 | 0 / 0 / 4 / 3 |

One of the 174 current target-visit pairs (office1-6/q14) had previously been checked with this depth imager. Its 16 original station-frame hashes and their signs reproduced. Removing this known case gave 45 / 8 / 60 / 60 under A and 15 / 1 / 97 / 60 under B in 173 legal cases. Removing the whole previously inspected recording left 95 legal cases on four visits (one with no legal actions). Their results were 29 / 2 / 28 / 36 under A and 6 / 0 / 53 / 36 under B. Restricting to legal targets with **zero evaluated frame overlap** with the 16 known photographs left 122 cases, with A counts 31 / 3 / 42 / 46 and B counts 8 / 1 / 67 / 46. Total distinct depth frames used were 89. These are new instrument evaluations on familiar physical trajectories, with many target-level technical repetitions.

Only five midpoint decisions differed from the full reader. On these five, A confirmed one partial report and two midpoint reports; B confirmed one each. The old-date and wrong-date controls can receive support on persistent structural features. Among 53 current claims issued and regionally adjudicated by both the partial reader and stale-copy rule, 45 partial claims agreed and 48 stale copies agreed. Among the 22 comparable misdated controls, both methods agreed with depth on 19. A current receipt preserves time-of-observation provenance, but this dataset does not show greater physical reliability than an older sign. No physical path or robot motion was altered here.

The lock, original decisions and raw-source reconstruction are in `PROTOCOL.md`, `LOCK.sha256`, and `REPRODUCE.md`. `audit.py` independently decoded source depth bytes, used an alternative projection and distance computation, and reproduced all 1,149 pixel-based target/station measurements, both criteria on all 174 choices, and the previously seen case. The 453 selected image-bearing compressed chunks contain 48,238,706 bytes. Both sensors' original ranges and source-derived detailed results stay local, in line with the dataset's distribution terms. [Original office dataset](https://lifelong-robotic-vision.github.io/dataset/scene.html) · [Pinned author release](https://huggingface.co/datasets/shixuesong/openloris-scene/tree/cbc03108723d08322b23d0338680bffa9404cce9)
