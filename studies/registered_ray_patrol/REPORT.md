# What an old laser viewpoint tells a returning service robot

A previously productive viewpoint predicted whether a fresh laser measurement would be interpretable. Of 465 candidate action–query pairs that had yielded a determinate older reading at a matched position, 376 (80.9%) yielded a determinate fresh reading, and 33 of those 376 returned the opposite class. Only 43 of 493 positions whose older reading was indeterminate yielded a determinate fresh one (8.7%). These are correlated candidate actions from 479 queries. Separately, among 221 queries with a disjoint, multi-station reference at both visits, 211 values agreed and ten reversed. The two denominators differ. These results support retaining the history of where evidence was obtainable. The small benchmark provides no evidence that physical site selection by the learned policy generally improves on choosing the nearer eligible site.

## Robot, visits and admissible actions

OpenLORIS-Scene contains genuine repeated recordings by a Segway Deliverybot S1. We used every office, corridor, home and cafe sequence with the common Hokuyo channel. The 19 official sequences contain 59,629 raw laser messages and 94,118 pose rows. The four named environments include an office connected to the corridor, so they are not four independent buildings. Office ground truth comes from OptiTrack. Other environments share a pose map constructed with laser SLAM. Across four first visits, three designated calibration revisits, and twelve heldout revisits, we acquired 2,929 native compressed chunks by byte range (1.139 GB). All 970 preregistered stations returned three distinct registered sweeps, for 2,910 selected scans. Every selected native scan contained 720 angular samples over approximately 180°, a crop from the 270° nominal hardware FOV. All 2,373 exact-timestamp comparisons of original bag poses to the separately released pose text matched all seven coordinates. A uniform station is a timed position on a real trajectory and does not imply that the motor actually stopped there. Only sensor acquisition is counterfactually selected.

The archived source projects questions at earlier laser echoes or part-way along a beam. A later query offers two stations only when the robot actually passed both on the same traversal, both had a geometrically eligible historic neighbor, and the pair met the frozen separation rules. The controller receives the checkpoint schedule and author-registered geometry before reading a current beam. It does not receive a current object location, room-semantic annotation or current reference. Independent current laser batches from other raw sweeps and stations separated by at least 0.25 m decide the reference or leave it unresolved. Every issued claim concerns a local registered laser-return or ray-through pattern at sensor height. The nominal fraction of 3-D room volume, object identity, route clearance and causation are outside that measurement.

In calibration 102/262 questions admitted a pair. Only 479/1,050 heldout questions did, in nine of twelve revisits. The other three yielded zero legal pairs. Separate query centers and repeated observations in the same environment induce dependence. Within a pair, median separation was 1.11 m and 6.32 s. Early and late readings have the same one-read charge. Every route completes its original walk. The procedure has no claim on additional navigation, autonomous physical dispatch or energy.

## Heldout physical measurements

| Method | Confirmed | Contradicted | Issued, unverified | Withheld |
|---|---:|---:|---:|---:|
| Carry old fact, zero sensing | 211 | 10 | 150 | 108 |
| Read early | 141 | 0 | 19 | 319 |
| Read late | 202 | 1 | 56 | 220 |
| Uniform choice, exact expectation | 171.5 | 0.5 | 37.5 | 269.5 |
| Nearer station | 204 | 1 | 57 | 217 |
| Prefer archived witness site | 205 | 1 | 56 | 217 |
| Six-bin calibration model | 207 | 1 | 59 | 212 |
| Choice with access to both audit outcomes | 219 | 0 | 56 | 204 |

The historical-site policy validated six of the ten reversals. The nearer site validated eight, and at least one site validated nine. Among the 95 queries for which exactly one fresh site was corroborated, the archived, fitted and nearer rules selected it 81, 83 and 80 times respectively. On an equal-visit mean of confirmed-minus-contradicted reports, the nearer rule (0.525) exceeded the archived (0.511) and fitted (0.513) rules. The old value produced more confirmed reports than any feasible fresh rule in the primary table, with ten contradictions. A fresh fitted read reduced contradictions to one, yet reduced confirmed reports from 211 to 207. At unit reward/cost for confirmation/contradiction, a per-query read fee above 5/479 would erase the fitted policy's pooled net advantage over old carry-forward.

Calibration judged independently whether selected station records later had a corroborated measurement. The six-bin fitted rule predicted 49.4% issued, 41.7% corroborated and 3.43% contradicted on the heldout choices. Actual rates were 55.7%, 43.2% and 0.21%. The old-transfer estimates were 76.2%, 35.3% and 5.99%; observed rates were 77.5%, 44.1% and 2.09%. The calibration data came from 102 legal queries in two of the three assigned calibration visits. Their probabilities are estimates, not risk guarantees.

## What the changed readings establish

Of 221 dual-reference queries, seven changed from a return to through, and three the opposite way. Five reversals survived all three endpoint/tube widths, four survived all six registered translations, and two passed both. In office1-6 and cafe1-2 the early laser site was inconclusive both times. The late site had supported an echo in the archive and a through ray on return. The older/newer late-station mismatches were 9.3 and 5.9 cm. The two candidate current stations were 0.95 m / 13.04 s apart in the office and 3.94 m / 6.49 s apart in the cafe. The office is the optically localized, documented object-change condition. No object-level label identifies what produced either echo.

**The independent depth imager did not corroborate either temporal reversal.** A post-primary, outcome-blinded-to-camera check examined this exact pair of cases using a RealSense D435i. In the cafe, 5/5 older depth audit stations supported through, despite an older laser return. On revisit, 2/3 evaluable depth audit stations supported through and one was indeterminate. In the office, all six original and all fourteen revisit depth audit stations were indeterminate. This establishes a change in the reobserved Hokuyo pattern, subject to registration, and bounds the semantic interpretation. The apparent contradiction between laser and camera cannot be attributed to a specific occluder or sensing mechanism from this comparison.

The figure uses the later viewing direction as the local horizontal axis. It shows relative physical station positions, the registered trajectory segment and one supporting beam from the middle scan. The lower panels show the most central qualifying beam from each of the three scans. Through rays extending beyond the top panels are clipped at +0.8 m; the lower panels give their full signed distance. The gray band is the return tolerance and the dotted line is the minimum through margin. The bottom labels give the separately acquired depth-camera judgement.

## Certifying which historical records the choice needs

The secondary model, frozen after the primary analysis, uses the 16 closest archived calibration action records for each candidate position. It optimizes the chance of a corroborated fresh report. Each genuinely shared record appears with opposite coefficients in the two action values and cancels in their difference. A lazy read resolves its original calibration outcome. Every returned certificate was checked against the general first-party binary-incidence solver. Across all 479 heldout tickets, the two supports overlapped in 259 cases and coincided exactly in 12. Candidate-specific records were genuinely distinct in 220 cases.

| Historical record requests | Full | Separate bounds | Separate, identical sets recognized | Shared bounds |
|---|---:|---:|---:|---:|
| Cold per ticket | 13,060 | 10,472 | 10,280 | 7,890 |
| Cache within each revisit | 1,229 | 1,072 | 1,071 | 965 |
| Cache across all revisits | 204 | 202 | 202 | 194 |

The shared and full methods chose the same action on 479/479 tickets. The midpoint, with no history reads and a nearest-station tie break, disagreed on 52. The full-model choice yielded 209 confirmed, one contradicted, 60 unverified and 209 withheld. Midpoint yielded 204, one, 57 and 217. Complete precomputation eliminates incremental label reads for every planner and gives no later cold savings. Counts refer to query-specific model entries, not independent sensors, downloads or computing time.

Compared with the identity-aware separate baseline, all nine nonempty visits saved records. Pooled saving was 4.99 entries/ticket (descriptive 95% paired visit bootstrap 3.38–7.10). The difference versus full was 10.79 (8.99–12.44). Confirmations improved over midpoint in four visits and tied in eight, including the three empty ones. The pooled difference was +1.04 percentage points (0.29–1.95). There were four nonzero physical improvements. An equal-likelihood sign flip over those four gives two-sided 2/16 = 0.125. Twelve revisit records share four named environment frames and the baseline acquisitions. Resampling visits describes sensitivity to their composition, not an independent-building population. With K=8 and K=32 the model gave 207 and 203 confirmations, respectively. The K=32 result falls below the no-read policy's 204.

For the alternative accuracy objective, a historical emitted answer without a reference retained [0,1] after lookup. The shared method certified 444/479 first actions and left 35 unspecified even after comparing against the full record store. Identity-aware separate bounds certified 383. The single fixed nearer fallback gave 209 confirmations and one contradiction for all three complete/bounded planners. Sparse truth removes the ability to promise that one station really is better for every work order. The per-visit table and all zero cases are in paired_visits.json. The physical observations were collected by the dataset authors; none of these choices were sent to a robot.
