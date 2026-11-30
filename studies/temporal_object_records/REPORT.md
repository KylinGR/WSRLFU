# A lamp in the earlier photograph can settle one question and leave another unanswered

In one matched bedroom view, a red desk lamp is visible in the archived robot photograph. The authors’ instance mask covers 1,223 pixels. The later photograph includes less of the desktop. It has no lamp mask and only 46.1% overall annotated coverage, below our 75% threshold for a negative reading. The earlier evidence is sufficient to reject “newly visible on this revisit,” whose definition requires an earlier negative. “Visible in both photographs?” remains unresolved. An archive-first controller reads one signed record for the first question. The RGB-guided controller chose the later record first on this case and needed two. The temporal question can be answered without guessing whether the lamp was physically present on the later day.

## Physical source and scope

The Giraff mobile robot recorded genuine domestic RGB-D sequences with author-provided object-category and instance masks. We preregistered a direct session-2 to session-3 contrast in the one dwelling with repeated named visits. We paired views from the same room and traversal using the earlier study’s grayscale and depth test, its withheld spatial correspondence check and one-to-one assignment. Among 6,797 candidate correspondences in 14 room/traversal pairs, 44 matched across 5 rooms, 18.83–19.50 hours apart. Median camera-centre offset was 10.0 cm. Two adjacent photographs from a single video cannot qualify. The camera field can shift at the image boundaries despite this spatial agreement. The analysis replays which existing signed records to request; there were no new motor commands. The extra session-1 to session-3 panel reuses known geometric correspondences from earlier work and overlaps in household and return views. [Dataset authors](https://mapir.isa.uma.es/robothome-dataset/) · [Original release](https://zenodo.org/records/3901564) · [Object labeling and projection](https://journals.sagepub.com/doi/10.1177/0278364917695640).

Each image was independently queried for door, window, chair, table, sofa, picture, pillow and lamp. The supervision is a propagated annotated object instance, so category evaluation concerns the named source observation. Every positive requires a qualifying localized instance. A negative requires no annotated pixels of that class and sufficient global mask coverage. Ambiguity persists otherwise. The two views provide dated propositions; the study does not assume stable instance identifiers or prove anything about furnishings in unobserved parts of the room.

For each of the 352 paired category questions, three work orders require persistence, new visibility or lost visibility. Each is a conjunction with differing signed literals. A single proved false literal can settle a negative answer without inspecting the other date. Otherwise the controller buys the other target row; it commits to positive only with both required signed rows. Any remaining uncertainty yields abstention. The simulated target-verification service reveals only the requested category in the dated row. Scoring uses the original masks after the policies have finished. This service stands for semantic verification that has already been provided by the authors. Its costs are record charges rather than measured human labor, travel or inference time.

## Heldout results

| Policy | Signed target reads | Current signed reads | Correct comparisons | Contradicted | Issued, unverified | Withheld |
|---|---:|---:|---:|---:|---:|---:|
| Open both dates | 2,112 | 1,056 | 663 | 0 | 0 | 393 |
| Archive first, stop when settled | 1,717 | 661 | 663 | 0 | 0 | 393 |
| Current first, stop when settled | 1,688 | 1,056 | 663 | 0 | 0 | 393 |
| Uniform order, exact expectation | 1,702.5 | 858.5 | 663 | 0 | 0 | 393 |
| Learned class frequencies, no RGB | 1,566 | 694 | 663 | 0 | 0 | 393 |
| Archived RGB plus class frequencies | 1,546 | 737 | 663 | 0 | 0 | 393 |
| Both RGB views | 1,536 | 780 | 663 | 0 | 0 | 393 |
| Foresight on both target rows | 1,464 | 661 | 663 | 0 | 0 | 393 |
| Reuse old sign for both dates | 1,056 | 0 | 590 | 3 | 22 | 441 |
| RGB-only, confidence at least 0.80 | 0 | 0 | 487 | 8 | 180 | 381 |

The learned RGB features use a frozen ImageNet ResNet-18 and three-way linear classifiers fitted on 641 actual front-camera photographs from the four other dwellings (5,128 named training reads). The reader distinguishes a source-confirmed positive, a coverage-qualified negative and an unknown by predicting those classes. The archive-only selector paid for an archived RGB preview on each cold work order and never previewed the current image. It predicts each endpoint’s probability of immediately refuting the required literal and orders reads by that probability per fee. The two-RGB selector previews *both* real frames and therefore cannot avoid accessing the current photograph. The purely RGB comparator queries both photographs and never asks for an author's target label. Its six positive contract claims included four definite errors. Of its 669 negative claims, four were contradicted and 180 remained unverifiable. For scale, the post-hoc always-negative comparator would have 648 corroborated, 15 contradicted and 393 unverifiable outputs. The RGB model’s high total accuracy among judged outputs is dominated by negative statements. This is an out-of-house relative-visibility reader, with no calibrated risk guarantee. Its ResNet preprocessing uses a center crop; reference labels are defined on the entire image. A large posterior is consequently insufficient evidence of either presence or absence.

On 319 work orders, the archive-RGB selector settled the comparison while leaving the current **target record** unopened. In 20 of those cases even an evaluator who consulted the later record could not assign a current sign. Archive-first made 395 such commitments, including 41 with evaluator-unknown current signs. Most savings are a consequence of the work order’s logical structure. The learned ordering saved another 20 reads relative to empirical class frequencies, but bought 43 more current verifications. Its room-level gains in signed reads against the frequency baseline were +20, +1, −4, +5 and −2. These are technical replicates within one home.

If current verification costs two units, the class-frequency policy costs 2,220 and archive RGB costs 2,265; both-RGB costs 2,245 before charging image preprocessing. With all three contracts and eight targets asked together and records permanently cached, all exact policies touch the same 704 distinct dated target entries and the same 88 distinct native masks. The benefit is in cold, task-specific commitments. There is no shared-batch disk-access advantage. Weights and ground-truth lookups differ from online reinspection of a physical room.

## Do the objects really change?

Among 352 date-paired classes, 184 had source-determinate signs at both dates. There were 169 consecutive negatives, 13 consecutive positives, one negative-to-positive and one positive-to-negative. With required global annotation coverage of 50%, the source had four sign reversals; at 90%, it had none. The two primary reversals were both image-edge cases:

- A bathroom door had 10,048 annotated pixels in the earlier view and zero later, with approximately 84% total mask coverage on both dates. Inspection of the actual RGB pair still shows part of a door handle at the left edge in the later photograph.
- A living-room sofa went from zero annotated pixels to 1,618. The positive “couch” mask projects near the right-hand chair and image boundary. The later photograph does not independently establish that a sofa appeared.

These are changes in the source-verification response. Neither supports a claim of object relocation or an independent physical disappearance. The lamp provides a direct example of a previously recognizable object and an insufficient current view, irrespective of whether any furnishing moved. The unit tests and native mask audit validate the operational comparisons against the released annotation service. They cannot repair projected labels or certify an unseen household state. Private after-the-fact viewing of the two primary reversals and lamp example informed this interpretation and did not alter the registered vocabulary or thresholds.

## Overlapping comparison and audit

For 42 session-1 to session-3 pairs, 415 of 1,008 comparisons were source-determinate. Full, prior-only and archive-RGB orders needed 2,016, 1,698 and 1,709 reads respectively. The RGB-guided order reversed its direction of advantage. Reusing prior signs gave one contradiction and 32 unverified outputs; RGB-only gave nine contradictions and 267 unverified outputs. The only nominal sign reversal was another projection of the sofa in the same dwelling. Do not pool the two panels into a larger number of independent homes or physical changes.

An independent mask decoder read 156 distinct native frames across both panels, checked 1,376 dated target receipts, and verified 24,768 exact policy outputs by enumerating all completions of every unopened field. Of these executions, 7,844 completed with only one signed record. All 33,024 policy events were accounted for. Raw household photographs and masks are intentionally not included in this private research directory.
