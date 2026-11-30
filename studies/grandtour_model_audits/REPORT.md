# Can an archived survey label be left unread before booking a new observation?

On 2,904 jobs from 37 held-out ANYmal D routes, the certificate that accounts for shared historical measurements made exactly the same first and subsequent booking decisions as the complete five-deployment model. When starting with no reviewed labels on each job, it required 166.36 historical displacement labels per job, compared with 172.70 for separate action bounds and 192.60 for complete context review. The difference from separate bounds was 6.34 labels [5.56, 7.11] using a two-sided deployment-bootstrap 95% interval, with every deployment equally weighted. Both methods used the same predeclared static query order for this comparison. Their separately adaptive query orders also produced the same aggregate differences on these particular records.

**Two important negative results.** A heuristic that substituted one half for every unknown historical measurement, without acquiring any historical labels, happened to reproduce all 2,904 bookings as well. It cannot certify its answers across compatible unreviewed records. And after sharing a cache over all jobs, the complete, separate and correlated methods all opened the same five physical coordinate files: 4,234,731 compressed bytes. The reduction concerns reviewed historical pairs and genuinely queried raw timestamps; it is not a claim about sensor energy, robot travel, or end-to-end computational acceleration.

## What the robot's archive can establish

Five calibration deployments contained 400 eligible historical jobs and 352 distinct timestamp-qualified candidate survey pairs (704 distinct raw timestamps). The same past early or late gate genuinely appears in different contingent booking plans for that historical job. Distinct physical gates and distinct historical tickets shared no pair or coordinate endpoint. One real example is job 151 in the 2024-11-11 Pilatus calibration deployment. Its early gate used original prism rows 2,396 and 2,416, 0.967 s apart. Directly booking early and a plan that books early after tracking is locked both use those two exact readings in this job. In the initially fresh, faster-command context, the shared certificate stopped after 288 historical reads. The separate certificate reviewed 299, including this pair. This is cancellation of an identical past source contribution in competing booking decisions.

The 352 eligible archived pairs contained 336 positive and 16 negative threshold readings. Across all 3,207 eligible gate alternatives on the 37 evaluated routes, 2,890 were positive and 317 negative. These values describe the auditor’s evaluation universe. The booking controller sees only its selected prospective gate. The full class distribution and the fact that policy-identical midpoint guessed well both limit an accuracy-improvement claim.

The target is a signed measurement of at least 0.30 m 3D prism movement across a one-second gate. A valid observed negative remains a signed negative; a gate lacking fresh coordinates remains unknown. Only a signed positive pays the alert reward. This distinction matters because complete historical tracking timestamps are granted for every method. For the older availability-only reward those timestamps already indicate survey-gate eligibility, making a costly unknown coordinate label scientifically misleading. Here the reward requires an actual pair of XYZ positions. Timestamp/command indexing is common to every method and excluded from incremental coordinate I/O. See the original [GrandTour dataset](https://grand-tour.leggedrobotics.com/dataset), [publication](https://arxiv.org/abs/2602.18164), and [CC BY-SA 4.0 data terms](https://creativecommons.org/licenses/by-sa/4.0/).

The empirical plan is allowed to decline, reserve one early or late gate, or pay for a real future lock-status reading and then choose. Incoming jobs expose only origin age and speed to planning. If the root purchases the status message, the controller next reads that observed bit and certifies the next booking. Only the selected terminal gate is queried for service. Zero additional historical reads were needed at this second step in the recorded cohort; this fact was checked, not assumed. The previously evaluated 37 routes remain the same 37 routes. The alert crop, calibration-audit algorithm, protocol and newly computed test policies are new. Seven of the 44 assigned test deployments have unavailable source topics and are retained in the missing-data record. No physical robot was rerouted.

## Caching, deployed bookings and a general exact comparison

| Model access | Equal-deployment mean labels per cold job | Sum over 2,904 cold jobs | Labels, fresh cache each deployment | Unique labels, one global cache | Distinct historical timestamps globally | Incremental global XYZ bytes |
|---|---:|---:|---:|---:|---:|---:|
| Complete model for the applicable context | 192.60 | 545,724 | 12,804 | 352 | 704 | 4,234,731 |
| Adaptive separate-action bounds | 172.70 | 488,922 | 11,402 | 313 | 626 | 4,234,731 |
| Adaptive shared-source certificate | 166.36 | 470,970 | 10,995 | 302 | 604 | 4,234,731 |
| Uncertified midpoint | 0 | 0 | 0 | 0 | 0 | 0 |

On the first chronological held-out job the complete applicable context required six labels (two XYZ files, 1,699,051 bytes). Both partial-model certificates concluded that declining was optimal after zero historical reads. The first job requiring partial-model reads was job 7 on that same mission. With a separate reset on each mission, all three certified/full methods touched the same five compressed coordinate files per deployment, 156,685,047 bytes summed across deployments. With an entirely empty cache on every job, the modeled sum of actual file payload sizes touched was 8,970,426,942 bytes for full review and 7,242,492,075 for each certificate. Cold totals were computed by physically executing one identical cold trace per public history and weighting those traces by their observed frequency, rather than redundantly loading identical data thousands of times. The persistent deployment-wide and global runs retained actual file/label caches.

The complete model, the correlated certificate, the separate-action certificate and the uninformed midpoint all returned 1,440 positive and 149 negative witnessed measurements. They left 1,315 requests without a signed result (1,127 declined, 188 attempted gates lacked eligible measurements); 39 paid preview queries led to 4 early reservations and 35 declines. Equal-deployment net utility was 0.43330 for each. Always book early returned 1,448 positive and 151 negative results with 1,305 unknown and no previews; its net utility was 0.39984 because of additional reservations. Alerts are statements about these sensor readings. Precision relative to unobserved true body motion, real-world false alarms at missing gates, or counterfactual trajectories cannot be inferred.

A generic integer minimax-regret implementation used 4,224 MILP solves (473 distinct partial-model states) to recheck exact stopping behavior under the same ordered source requests. It agreed on all 618 recorded pre-stop prefixes and the 20 certified roots/continuations across the observed public histories. A separate in-run generic comparison agreed at all 311 retained persistent partial-model points. A second audit matched all 3,304 eligible calibration plus evaluation jobs against independently rebuilt original survey records and verified all 2,904 realized terminal outcomes for every control. The generic solver and the shared-source procedure certify the same model; no claim is made against a general exact planner given the same source identities. The advantage over independent bounds concerns the number of historical labels needed for that guarantee under the specified accounting. No new data were uploaded or submitted for review.

## Fresh and partially reviewed archives

We locked four location-exclusion refits after the initial experiment and before computing any of these four results. The same previously studied 37 field deployments are evaluated in every row. No target weight, receipt or task price was changed. A match is against the complete model refitted after excluding the specified location. Both certificates and the zero-read midpoint matched that fold's complete model on all 2,904 paths in every row.

| Calibration location removed | Remaining jobs / physical pairs | Changes to first booking vs all five archives | Full / separate / shared cold labels per job | Supported positive / negative / unknown | Equal-deployment utility |
|---|---:|---:|---:|---:|---:|
| ETH Polyterrasse | 335 / 264 | 0 | 142.980 / 122.511 / 117.901 | 1,440 / 149 / 1,315 | 0.433298 |
| Jungfraujoch (both visits) | 323 / 249 | 111 | 148.494 / 128.619 / 125.586 | 1,434 / 149 / 1,321 | 0.431863 |
| Grindelwald | 317 / 257 | 0 | 137.844 / 117.951 / 113.341 | 1,440 / 149 / 1,315 | 0.433298 |
| Pilatus | 225 / 286 | 0 | 155.787 / 154.838 / 149.074 | 1,440 / 149 / 1,315 | 0.433298 |

Leaving out Jungfraujoch eliminated all 39 preview purchases and all 72 late bookings. In that fold the refitted plans made 1,773 early bookings and 1,131 declines. The other three exclusions preserved the original booking decisions despite substantial changes to the number of historical source pairs. Across all exclusions the separate-to-shared saving ranged from 3.03 to 5.76 cold historical labels per field job.

For each of 16 randomly ordered initial audit inventories, we granted the specified fraction of the 352 historical labels before the first field job. Verified labels persisted across jobs. The following are additional distinct pairs required for the complete stream, with median and full range across inventories. Initial labels can be stored without an open copy of the compressed XYZ file.

| Already audited | Full | Separate | Shared |
|---|---:|---:|---:|
| 0 / 352 | 352 | 313 | 302 |
| 88 / 352 | 264 | 236 [232, 240] | 224 [218, 227] |
| 176 / 352 | 176 | 157.5 [154, 171] | 143 [121, 155] |
| 264 / 352 | 88 | 78 [73, 86] | 56.5 [49, 67] |
| 352 / 352 | 0 | 0 | 0 |

The baseline empty global cache left no byte saving. With 75% already reviewed, the shared certificate's median raw payload fell to 3,389,875 bytes; full and separate always touched 4,234,731 bytes. With 50% already reviewed, even the shared median was still 4,234,731 bytes. With all reviews already cached no method reopened XYZ. These are scenarios for archival access on this source layout. They do not measure human inspection time or the accuracy of a noisy human label.

## Runtime and measurement limits

A five-repeat local timing check with rotated method order and warm operating-system pages included all 2,904 online bookings and a single persistent archive cache. Median wall times were 0.303 s for vectorized eager whole-archive preparation, 0.345 s for scalar complete review, 0.357 s for shared certificates, 0.407 s for separate certificates and 0.006 s for midpoint. All methods matched the original full decisions. The comparison excludes common timestamp indexing and current-route evaluation. The efficient complete reader was fastest among the decision-certified alternatives. Individual timings, CPU seconds and raw bytes are in storage_timing.json; exact wall times depend on the executing machine.

There is no second independent source of true displacement during unavailable or erroneous survey observations. Sensitivity and specificity for underlying real motion are therefore unidentified. A <=0.20 s qualification tolerance applies to both measured endpoints; the signed receipt describes the thresholded displacement of the actual two fresh samples. Survey baselines, complete data access and zero-read midpoint give identical measured service here. The added guarantee of a certified method concerns its entire set of possible unseen archival values under the frozen empirical plan and tie rule.

## Which archives really existed before the field run?

All five reference deployments and all 37 evaluation deployments have different identifiers. However, nine evaluation runs (599 jobs) began before the final reference deployment was collected. The main result describes a fixed-archive replay. A separate date-locked analysis allowed only calibration deployments dated strictly before the day of each evaluated mission. It used all six naturally occurring archive sizes, zero through five deployments. Current field and earlier test outcomes contributed no calibration labels.

| Earlier calibration files | Field deployments | Jobs | Changed bookings vs complete five-source model |
|---:|---:|---:|---:|
| 0 | 2 | 155 | 61 |
| 1 | 2 | 59 | 53 |
| 2 | 2 | 129 | 0 |
| 3 | 3 | 256 | 0 |
| 4 | 3 | 242 | 0 |
| 5 | 25 | 2,063 | 0 |

For the 35 deployments and 2,749 jobs with prior field data, the complete, separate and shared decisions used 168.315, 154.217 and 148.679 labels per cold job (equal deployment weighting). They made 1,390 positive and 147 negative signed reports and left 1,212 jobs unknown. The zero-read midpoint also matched every one of these chronological full-model bookings. The two first-day deployments had no training history and declined all 155 jobs. With those included, historical-only controllers differed from the complete five-source bookings on 114/2,904 jobs, produced 1,367 unknown and had equal-deployment utility 0.416723. All 2,904 jobs kept identical bookings across exact/partial/midpoint *within* their chronological comparison. Before any later epoch was evaluated, the initial empty-archive case exposed two implementation omissions. The preserved amendments pass an explicit empty row set to the registered decline fallback and write zero for absent outcome categories. Protocol, cases, prices and decisions stayed as specified.
