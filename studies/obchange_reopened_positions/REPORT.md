# Which part of yesterday’s object record does a mobile patrol need today?

A Toyota HSR recorded five environments 26 times. Between visits the data collectors rearranged a subset of labeled objects. We took every adjacent recorded pair within each room and assigned one work order per distinct non-floor name observed on the older visit. This gave **21 visit pairs, 169 dated work orders and 29 distinct names**. Different orders within a room share actual scans. The controller buys annotation-assisted readings of recorded support surfaces; all movement in these recordings was performed by the original robot. [ObChange archive](https://researchdata.tuwien.at/records/y3ggy-hxp10) · [Dataset authors’ paper](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.828732/full)

## What the first missed surface tells the patrol

The first support surface predicted from previous geometry returned the target in **65/169** cases. For the **104** misses a controller continued opening surfaces on the same recorded visit. It later found the name in **52**, directly contradicting a statement that the object had disappeared after that first look. The other **52** had no qualifying named observation anywhere in the searchable records. Continuing yielded 117 sourced current locations using 806 whole-support reads. The leave-one-room-out trained order also found 65 on its first look and eventually 117, using 854 support reads. File order alone found 44 initially and 117 at exhaustion, using 842 reads. A simple search that keeps a missing name pending and uses the same support order reproduces these results. Searching one, two, four or all supports yielded 65, 76, 90 and 117 named observations with 169, 273, 443 and 806 paid calls.

## The same observation, two next questions

After the search produced a current position, NOW required that position in the published coordinates. SHIFT asked whether its horizontal displacement from the earlier named measurement was at least 0.25 m. A prespecified 0.05 m sensitivity allowance yields “large” for measured distances at least 0.30 m, “small” for distances below 0.20 m, and an indeterminate threshold band in between. If the current named position could not be measured, the work order stayed pending. The 117 present-date successes required **zero** historical coordinate reopens for NOW. Among all 169 tickets, full-coordinate SHIFT yielded **77 large, 36 small, 4 in the threshold band, and 52 with no current location**. Both the interval rule and a generic lazy geometry comparison reproduced every fully read classification.

| Old information available at dispatch | Cold historical reopens for SHIFT | Results after reopening |
|---|---:|---|
| Name and the bounding rectangle of its old support | 84 | 44 large, 36 small, 4 in the threshold band |
| Name and its 0.5 m historical grid cell | 49 | 9 large, 36 small, 4 in the threshold band |
| Open the fine position for every currently observed name | 117 | 77 large, 36 small, 4 in the threshold band |
| Open every old record before the search | 169 | Same final outputs on all tickets |
| Retain every fine coordinate at directory creation | 0 | Same final outputs on all tickets |

For example, a BigRoom patrol found a chips can on visit 3 after missing it on the first current support. Its current position answered NOW immediately. The older 0.5 m grid cell allowed displacements of 0.209–0.776 m, leaving SHIFT unsettled. Opening visit 2’s position gave 0.310 m and established “large” under the declared tolerance. On the following pair the earlier cell allowed 0–0.477 m and the opened value gave 0.129 m, establishing “small.” These are changes in reconstructed centers for a name. A room-specific physical object’s path and the actual motion that might have produced those coordinates were unobserved.

Among 117 present-date receipts, 33 SHIFT orders could be settled from the broad envelope and 68 from the grid envelope. In every one of those cases the shared conclusion was “large.” Guessing the midpoint of the broad rectangle gave 36 statuses different from full-coordinate evaluation; the grid midpoint gave 20. At 0 m/0.10 m registration allowances, respectively, the broad rule opened 81/86 old files and the grid rule opened 49/51. All 169 known fine coordinates lay inside both of their published enclosing rectangles. The nearest old/current table centers had identical coordinates for every ticket, consistent with reused table metadata. Their agreement cannot measure the registration error.

| Room | Dated jobs | Named at current visit | SHIFT large / small / threshold band / missing | Old opens, broad / grid | Current support reads, nearest / fitted |
|---|---:|---:|---|---|---|
| BigRoom | 71 | 49 | 34 / 13 / 2 / 22 | 25 / 16 | 482 / 500 |
| Kitchen | 21 | 15 | 12 / 2 / 1 / 6 | 15 / 6 | 30 / 30 |
| LivingArea | 23 | 14 | 14 / 0 / 0 / 9 | 12 / 2 | 167 / 195 |
| Office | 16 | 8 | 6 / 2 / 0 / 8 | 8 / 5 | 40 / 40 |
| SmallRoom | 38 | 31 | 11 / 19 / 1 / 7 | 24 / 20 | 87 / 89 |

Cold current probing accessed 5,118,652,070 compressed bytes with repetitions. The historical directory cost 152 bundles and 860,956,971 bytes once. With warm query caches, broad / grid / full-coordinate-on-present reached 159 / 155 / 161 distinct bundles, respectively, excluding directory construction. Including the original index in the persistent cache makes all three reach exactly **187 bundles / 1,054,250,223 bytes**. The simple retained-coordinate comparator stores 169 pairs of doubles, an additional **2,704 numeric bytes** beyond the shared index metadata, and incurs no historical disk reopens. Consequently this study establishes when old precision is needed by the work order. It shows no overall storage or sensing advantage for discarding that precision after ingest.

## What the native depth stream supports

Fused point clouds gave a positive return on the registered old supporting patch on 69/169 tickets at nominal alignment; 59/169 passed all five planar offsets. Thirty old centers lacked the required raised-object reference, and 70 more had no qualifying patch return. For a stricter nominal check, all nine patch cells met the density rule in 66 jobs. Twenty of the 52 absent current names had a robust local supporting-patch return. The geometry establishes observations of a small patch independently of the name label. Other points on the support, the target’s present identity, and whether it physically left the room stay unresolved.

The preregistered raw-depth remeasurement used **five** old named locations in the first adjacent Kitchen pair. The two native ROS1 bags contain 1,498 and 1,506 registered depth frames; temporal sampling retained 100 and 101. The map-to-optical transform and time-paired intrinsics were valid for 99 and 100. Four of the five old anchor points had a qualifying old-time depth hit to support their registration. **One** showed at least two spatially separated later clear rays with no near hit at nominal coordinates. **Zero** survived all seven prespecified ±0.02 m coordinate offsets and that old-time control. At the nominal tomato-soup-can anchor, 15 later rays cleared the point; the negative z displacement lost the clearance criterion. These measurements leave physical removal unconfirmed. The authors' current whole-room product was optional and was not needed for these within-stream results. An independent implementation decoded both original bags, reconstructed rotations and translations, and matched all **1,339** valid point/view/offset classifications. Two different reductions of the same RGB-D data do not supply independent sensors.

The independent decision audit checked all assignments and 468 nontrivial ordering/geometry-policy comparisons. An independent source reader recomputed 187 PCD boxes and 217 qualifying named centers. Source-level eligibility relies on the authors’ instance and floor annotations. See the input-format note for two corrections required by the original archive. [Machine-readable aggregates](public_summary.json) · [Reproduction](REPRODUCE.md) · [Source audit](source_verification.json)
