# The robot can report a surface before choosing an object proposal

In 176 follow-up object-dates, permanently storing two color bits per bin and issuing fieldwise commitments produced **25 verified current-surface reports**. Requiring a unique fine decision from the same header and the same enclosure produced **13**. The twelve additional reports all match the publisher's point masks. Every precise candidate decision, including every abstention, agreed between the two policies on these trajectories. Next-date routing changed for six first requests and three shared acquisition sets. The fieldwise controller bought 116 original point clouds during follow-up versus 119 for the all-or-nothing rule. The full reader produces 43 correct surface reports. [Registered design](PROTOCOL.md) · [Full numerical record](results.json)

A subsequent original-mask analysis separates overlapping point regions from genuinely different measured locations. In the Office, two possible readings of the same one-bit header select an annotated mug or a different annotated chips can 0.915 m away, while every possible output remains on surface 0. The alternate was reproduced by assigning 8-bit RGB values to the same historical 3D points and applying the unchanged feature extractor. Among the 12 new support reports, all point masks are verified, nine admit a much narrower 10 cm common position, and three remain spatially broad in the enclosure. [Physical endpoint audit](PHYSICAL_REPORT.md)

## A physical example with a genuine ambiguity

The historical card for the cups in the LivingArea room prioritizes surface 3 on visit 2. In visit 3 the original held-out reader would select proposal 0 on surface 0. Exchanging two color channels in the integer histogram of the historical card preserves **all 18 bytes** of its one-bit code and residual norm. The full reader now selects proposal 9 on exactly the same purchased surface. Two possible outputs exhaust the certified outer set, and both identify surface 0 and move the next search priority there. The two candidate centers differ by 8.4 mm and the proposal point-set Jaccard is 0.726. Both match the same authored cups mask. All 339 points of the first proposal and 457 of the second proposal’s 467 points belong to that 638-point mask. This pair establishes a fine-segmentation ambiguity, and the current mask independently locates the cups on surface 0. This is the first use of the original card within its three-date window. The second appearance is a physically interpretable change to the feature histogram; it was not a second recorded observation. [Measured scan collection](https://doi.org/10.48436/y3ggy-hxp10)

| Reconstructed item | SHA-256 |
|---|---|
| Shared 18-byte historical header | `754e5edce5c918d4eb88ec1c7fd332eff10252f27ee6dab16837b98aa85b6590` |
| Alternate old appearance (77 little-endian float64 entries) | `6b4c3c036fdd9509dafe6d47fa2cd231906f51fea97b37951254649248f5b04e` |
| Locally generated 462-policy trajectory archive | `6159825d66c80a00688d199e86c28db535c06b19425ca97e0058f9b842659d05` |

## Independent commitments on identical histories

All rows below use the same 389 nonempty decisions along the full reader's original trajectories at the nominal 80% train-room precision threshold. Every possible full output is enclosed within a computed set of candidate IDs and OPEN. Fields A (precise output), B (current surface or no positive claim), and C (next priority when signing, otherwise the retained historical priority) are computed by mapping that same set. A single resulting value supports a commitment. A retained old routing priority supplies no new claim about where the object currently is.

| Historical header | A fixed | B positive while A ambiguous | Of those confirmed by masks | Byte-exact pair changes A with certified B | Integer-feasible subset | C fixed while B ambiguous |
|---|---:|---:|---:|---:|---:|---:|
| Four block moments | 107 | 19 | 17 | 3 | 1 | 69 |
| One bit per bin + radius | 92 | 20 | 20 | 9 | 3 | 55 |
| Two bits + radius | 207 | 20 | 20 | 10 | 1 | 70 |
| Four bits + radius | 328 | 16 | 14 | 3 | 0 | 23 |
| Eight bits + radius | 384 | 1 | 1 | 0 | 0 | 4 |

An ambiguous A means its precise output still permits multiple values. In particular, it may allow two distinct positive candidates. An OPEN full-reader output itself denotes no current signature. Four bit and block summaries each added two surface claims contradicted by the current annotation on another surface. The certificate guarantees agreement with the defined reader for all compatible appearances. Its semantic correctness is separately scored against sensor annotation. Two bits determined 297/389 route fields, including seven nontrivial changes of priority when A was unresolved. The 70 cases with fixed C and ambiguous B all retain the old priority. No choice among those trajectories can establish new present location.

Among 88 first usages of the originally labeled historical cards, the counts (A fixed / extra B / C fixed despite ambiguous B) were 18/6/23, 17/6/17, 36/6/21, 65/6/13 and 83/1/4 in ascending order of the rows above. The two-bit observer saw one strict identity-changing pair with certified B in this subset. The one-bit observer saw three, two realizable in the original integer histogram model. We also retain all 158 first uses including later written cards. The final results book reports these separately. [Cold matched study](cold_results.json)

## Do surface-only writes affect subsequent recorded action?

The paper's primary follow-up endpoint includes both later visits in each of 11 overlapping historical windows. The 176 object-dates correspond to 145 distinct room/date/name triples across five rooms. Search sees only the contents of original native scans purchased on that date, shared among target jobs. Certifying a coarse support can end its support-level work order for the date, and that surface can change the first purchase on the next date. A new appearance requires a certified exact proposal. A distinct sensitivity policy keeps searching for the identity even after a coarse report. Source masks, old full appearances and unpurchased contemporary observations are available only to post-seal validation. Outside-room gallery and calibration thresholds are frozen.

| Threshold, policy | Fine correct / different name / unsupported proposal | Current support correct / witnessed elsewhere / undocumented | Follow-up grants |
|---|---:|---:|---:|
| 80%, full | 43 / 4 / 6 | 43 / 6 / 4 | 114 |
| 80%, ordinary two-bit score | 36 / 3 / 15 | 42 / 9 / 3 | 116 |
| 80%, two-bit atomic certificate | 13 / 1 / 3 | 13 / 3 / 1 | 119 |
| 80%, two-bit fieldwise certificate | 13 / 1 / 3 | 25 / 3 / 1 | 116 |
| 80%, two-bit fieldwise, continue fine search | 13 / 1 / 3 | 25 / 3 / 1 | 116 |
| 90%, full | 30 / 2 / 1 | 30 / 2 / 1 | 121 |
| 90%, ordinary two-bit score | 21 / 1 / 6 | 24 / 3 / 1 | 123 |
| 90%, two-bit atomic certificate | 10 / 0 / 0 | 10 / 0 / 0 | 125 |
| 90%, two-bit fieldwise certificate | 10 / 0 / 0 | 16 / 0 / 0 | 124 |

At 80%, the fieldwise and atomic states exposed 3,192 total bytes at registration across 114 stored two-bit cards each. This excludes shared object names, geometry, outside-room gallery and other format metadata. Fieldwise sent no request to recover the discarded fine color data. The fieldwise 12 additional correct reports cover 10 distinct object-dates, nine physical room/date scans, four of five rooms and seven of eleven historical windows. At one bit the same count of 12 additional verified reports spans all five rooms. At four bits some coarse reports are incorrect. At eight bits no follow-up surface report is added at either cutoff. Both all-or-nothing and fieldwise are conservative at low bit depth; the ordinary plug-in and full policies cover more targets, with different error profiles. [Deduplicated support reports](unique_dates.json)

Cold-call measurement determines a model's logic on precisely the same history. The longitudinal result compares real-record acquisition policies that can visit different recorded surfaces. These are digital access interventions in mobile-robot records. The movement, time budget on the actual robot, actuated path choices, and work-order priorities did not change in the physical experiment.

## Verification

The assembly ran 462 complete three-date policy windows and granted 6,622 native PCD reads across modes. The independent evaluator re-decoded 111 distinct purchased files (28,245,675 original points), checked 17,269 calls, and read 217 native masks with 471,509 indices including all 88 originally labeled test cards. The actual full output lay in every sound fieldwise/atomic set on the history encountered by that specific policy. The 12,454 nonordinary, nonfull cold-or-live policy queries across both thresholds included empty or missing-cutoff readings. Cold counts separately matched from the earlier native full trajectories and newly acquired full trajectories. A fresh second source-prepared work tree generated exactly the same 462-window trajectory digest. A finite-box test independently checked the analytic enclosure on 123,867 possible fine-score inputs at 1,909 box/threshold configurations including ties. [Score-box checks](bound_verification.json)

Host timing is registered and delivered separately. [Timing design](TIMING_PROTOCOL.md) · [Reproduction entry](REPRODUCE.md)

Across six counterbalanced native timing repetitions, the fieldwise policy used 154 measured point clouds over all dates versus 157 for the all-or-nothing policy, with 15.51 MB fewer uncompressed PCD input bytes. Sum of paired window medians declined by 0.58 s over all three dates of all eleven windows, from 19.58 s to 19.00 s on one warm-file CPU thread. One of six complete-corpus repetitions was slower. [Host latency experiment](TIMING_REPORT.md)
