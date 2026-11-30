# What held back evidence-supported service on real robot recordings?

With a perfect reader of the registered reference, the mobile robot could have supported **324 of 348** ordered-chair jobs using the existing images and allowed motions. With the original frozen detector and the best possible choice of route it could have supported **148**. The fitted policy actually supported **116**. The earlier policy that reads the origin fields before giving up access to them already attained all 148, but issued 60 unsupported answers and cost more. The main loss of supported service arose in producing valid receipts from purchased views. A new planner using this same sensor interface cannot remove that limit.

This is a registered diagnostic of the published 87 Robot@Home routes after their original outcomes were known. All four questions per route and all three held-out homes are retained. A correct field-level negative establishes absence of a sufficiently labelled chair in that image. A positive must cite a localized qualifying chair. The archive does not establish emptiness of an entire room. The front image is context. The other three are distinct evidence fields, L and R at the origin and M reached by a recorded motion of at least 0.45 m. Reaching M closes both origin sensing opportunities. An oracle here searches only recorded, legally purchasable views. Source annotation and future observations enter the diagnosis only after the actions were executed.

| What happened to the fitted planner's jobs? | Jobs | Share of 348 | 95% interval across recordings within these homes |
|---|---:|---:|---:|
| No complete proof in the original annotations along any legal route | 24 | 6.9% | 3.0–11.3% |
| A reference proof existed, but the frozen detector could not supply one along any route | 176 | 50.6% | 37.2–62.3% |
| Valid detector readings existed, but the policy did not purchase a complete proof | 32 | 9.2% | 5.2–12.8% |
| The purchased fields held a valid proof that the policy did not issue | 0 | 0% | observed zero |
| A supported report was issued | 116 | 33.3% | 22.5–46.6% |

The detector recovered 148/324 reference-solvable jobs (45.7%, 95% interval 34.2–59.2%). The policy served 116/148 detector-solvable jobs (78.4%, 66.4–88.7%). Among its 159 issued reports, 116 were supported (73.0%, 61.7–82.3%); 43 were unsupported and 189 jobs were deferred. The three homes contributed 188, 60 and 100 jobs, with 55, 25 and 36 supported. These are descriptive 20,000-replicate intervals resampling whole recordings within these homes. They do not estimate variation over a population of new homes. An inaccessible proof can involve indeterminate source annotation. The 32 untaken opportunities can reflect a rational cost tradeoff.

Fitted mean reliability among the 159 submitted proofs was 74.2%, against 73.0% observed. This aggregate conceals variation with proof length. For a single positive, estimated support was 58.8% and 23/37 (62.2%) actually passed. For a negative then a positive it was 55.5% versus 9/20 (45.0%); for two negatives then a positive it was 52.4% versus 0/2. The 100 all-negative reports had mean fitted reliability 84.1% and 84 passed. Two observations provide little information about population reliability for the longest positive proof.

## Which part of perception?

Among the 176 reference-solvable jobs that the detector could not substantiate, the first unusable prerequisite in question order was an ambiguous detector value for 127, an incorrect sign for 34 and a misplaced positive box for 15. The same field can affect multiple work orders. Of 148 reference-supported named positives, 60 retained a detector proof. Of 176 reference-supported complete negative answers, 88 did.

A separate post-diagnosis registration examined the unchanged network's other retained boxes. We reprocessed all 261 distinct candidate fields from original RGB. The highest-scoring chair and its box or absence exactly reproduced the purchased receipt on every field. Of 47 reference-positive fields, 27 had a correctly localized highest-scoring chair above the original threshold, 32 had one when the threshold was removed, 39 had one among all retained chair boxes and 43 had one among all retained categories. Of 207 reference-negative fields the original reader gave 153 valid negatives, 43 ambiguous readings and 11 false positives. The remaining seven fields had an indeterminate reference.

Giving an oracle free verification of **all negatives** while retaining the original top-positive/threshold criterion raises the maximum from 148 to 258 named jobs. Also letting that oracle choose a correct retained chair at any native score raises the maximum to 302; permitting any retained category raises it to 312. These are capabilities under successively stronger oracle assumptions. Free verified negatives and gold-guided box selection are unavailable to a deployed reader.

## Did the change of endpoint matter?

The fitted policy changed its endpoint in 30 of 174 matched priority interventions. Count a pair only when both orders have support. Allowing any legal route gives 30/30 with the reference reader and 7/30 with the actual detector. Restricting each order to the policy's chosen endpoint gives 10 and 3 respectively. Restricting each to the specific purchased views gives 1 and 1. The one doubly supported pair remains the sole actual success of this kind. This decomposition attributes neither 30 successful interventions nor sole responsibility to perception.

A secondary existence question on the same images asks whether any of the three fields contains a registered chair. The frozen detector could prove 45/87 such jobs on some route, including 17/87 without leaving the origin and 10/87 after immediate departure. By comparison, named first-field jobs could be proved on 36–38/87; when M had priority none could be completed at the origin, while 14/87 could when a side camera had priority. The underlying dataset and detector are identical. These are retrospective counterfactuals. The fitted existence planner actually supported 38/87, tied the fixed order in supported service, and its realized cost was 12.003 versus 12.037. Randomizing the first move using fitted action values followed by exact adaptation cost 11.953 and supported 35.88/87 in expectation.

## Prices and strong alternatives

A paid read costs one unit. The original objective charges two units per metre, twelve per deferral and twenty per unsupported answer. The training-only finite-horizon model is solved exactly. The same uncertain observer is used by the fitted fixed schedule (with adaptive stopping), a front-conditioned query-blind initial choice followed by adaptation, and a value-weighted random first choice followed by adaptation. The latter's outcomes are exact expectations over its first-action randomization. The oracle sees the test outcomes in advance and either buys the cheapest legal supported proof or defers immediately. Its lower realized cost cannot be obtained merely by enumerating the online action tree.

| Travel / deferral price | Adaptive cost | Fitted fixed cost | Query-blind first cost | Randomized first cost | Fully informed lower bound |
|---|---:|---:|---:|---:|---:|
| 0 / 12 | 11.750 | 11.652 | 11.862 | 11.722 | 8.908 |
| 2 / 12 | 12.222 | 12.117 | 12.322 | 12.287 | 9.278 |
| 8 / 12 | 13.084 | 13.024 | 12.937 | 13.141 | 10.387 |
| 2 / 6 | 7.000 | 7.000 | 7.000 | 7.535 | 5.830 |
| 2 / 18 | 15.120 | 14.979 | 15.160 | 15.017 | 12.726 |

At the original price, the original fixed-minus-adaptive paired cost interval was [-0.294, 0.115], and query-blind-minus-adaptive was [-0.201, 0.409]. At the low deferral penalty the fitted adaptive and fixed policies always withheld after their compulsory front read; conditional report reliability is undefined. At the original penalty the chance to inspect camera fields had operational value, but these data do not establish a benefit from the adaptive policy over the strong controls.

## How much new testing is possible on this source?

A metadata-only scan removed every recorded interval already used across the 158 old training and test routes. It searched all legal start/end combinations remaining under the original motion/timing criteria, and used earliest-finish packing for the maximum number of disjoint intervals. Only three held-out windows remained, across three recordings all in one home; only one training interval remained. Forbidding previous camera quartet endpoints left both counts unchanged. The minimum prospectively declared for a defensible new test was 40 fresh windows across 10 recordings and all three test homes. No new held-out robot study was run on those residuals. Independent raw-source checks on the existing held-out study re-decoded 348 source image/mask pairs, checked 8,037 paid RGB hashes and 2,784 policy ledgers. The independent certificate verifier enumerates binary completions of verified field readings rather than calling the diagnostic solver.

[Original diagnostic protocol](PROTOCOL.md) · [Subsequent proposal diagnostic](PROPOSAL_DIAGNOSTIC.md) · [All decomposition and interval results](diagnosis.json) · [All five price settings](price_results.json) · [Source audit](native_audit.json) · [Reproduction](REPRODUCE.md)
