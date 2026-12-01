# Reading a named object from a real HSR visit with the current annotations withheld

A Toyota HSR's current colored point cloud supported **52 verified object-location reports in 65 signatures** from 169 historical work orders. The reader compared unlabeled candidates with appearance records from other rooms and a dated example of the requested object. Its query-time input contained no current author-labeled object names, point masks or coordinates. A nearest-old-position reader obtained 19 verified reports at the same retrospective 65-signature budget. This addresses the perception gap in the earlier annotation-assisted replay. The remaining 13 signatures made mistakes or lacked a verifying object mask. A signature by this reader is a prediction that requires evaluation, not a correctness certificate. [ObChange Dataset, Edith Langer, TU Wien](https://doi.org/10.48436/y3ggy-hxp10) · [Source authors' study](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.828732/full)

## Tasks, observations and scoring

We retained all five real rooms, 26 controller-independent surveys, 21 adjacent visit pairs, and 169 prior-name work orders spanning 29 requested names. Of those, 117 had a current source-annotated position and 52 had no qualifying name in the recorded surfaces. Missing annotations tell us that this benchmark cannot verify a current location. Physical disappearance and a complete census of objects in a room remain unmeasured. Multiple work orders reuse the same visit and the effective room-level sample size is five.

During a current visit the reader uses RGB, XYZ and the author's geometric support planes and hull points. It segments above-table occupied cells using elevation thresholds and connected components, with extra color-seeded proposals. Rotationally invariant horizontal extents, observed heights and smoothed color histograms describe each cluster. The previously recorded same-name card supplies a masked earlier appearance and a coordinate registered by the source author. All other named training examples come from four different rooms. The gallery-only control excludes the earlier held-out-room appearance. Other-room surveys are a fixed offline dictionary and no calendar precedence for them is assumed.

The full set of 187 surface reconstructions produced 3,621 unlabeled proposals. The 21 current test scenes contributed 2,933 proposals. The verifier demanded the same current name and support, at most 10 cm center error, at least 50% candidate purity and at least 10% coverage of the reference mask. An oracle choosing among these same proposals could answer **102/117** current-witnessed jobs. Of 15 remaining jobs, eleven lacked a candidate center within tolerance on the correct support. Four had a nearby candidate that failed mask overlap. Every one of the 169 work orders had some geometric proposal available.

| Reader | Signed / 169 | Correct | Different annotated name | Unverified background or mixture | Signed when current name unwitnessed |
|---|---:|---:|---:|---:|---:|
| Always abstain | 0 | 0 | 0 | 0 | 0 |
| Nearest old XY, forced | 169 | 23 | 51 | 95 | 52 |
| Color only, forced | 169 | 56 | 53 | 60 | 52 |
| Shape only, forced | 169 | 38 | 58 | 73 | 52 |
| Only the previous appearance | 169 | 66 | 62 | 41 | 52 |
| Only the other-room gallery | 148 | 63 | 43 | 42 | 39 |
| Fused color and shape without negative class comparison | 169 | 73 | 53 | 43 | 52 |
| Fused appearance, always sign | 169 | 75 | 48 | 46 | 52 |
| Fused, 80% validation target | 65 | 52 | 7 | 6 | 6 |
| Fused, 90% validation target | 43 | 34 | 5 | 4 | 5 |
| Nearest old XY, either validation target | 0 | 0 | 0 | 0 | 0 |

Correct, different name and unverified sum to all signed decisions. The final column overlaps those categories. The forced fused reader localized 75/117 reachable named jobs (64.1%) and 75/102 jobs with a qualifying candidate (73.5%). It gained 54 correct jobs that the forced location-only comparison missed and lost two the location-only rule got right. The earlier-only and other-room-only controls each recover useful object appearances on their own. In the paired fused versus earlier-only comparison 61 jobs were correct for both, 14 only for fused and five only for earlier-only.

The seven primary-rule name swaps can be inspected individually. The pudding and gelatin boxes were each mistaken for the other on one job. Two requested cups matched a different cup identity. The remaining three swaps were a chips can reported at a mug, a bowl at a mug, and a pear at a peach. Four of the seven swaps occurred when the requested current name was unwitnessed anywhere in the searchable supports. Among the six unverified signatures, the current scan contained a qualifying reference for the requested name on four jobs. [Complete primary-rule error table](failure_types.json)

## Selective signatures under room transfer

For each held-out room, candidate rankings for calibration were produced four times, each time also holding out one of the other rooms. A cutoff needed at least ten calibration signatures and the chosen empirical precision, and then maximized calibration coverage. No held-out current outcomes chose the cutoff. The 80% operating point signed **65/169 (38.5%)** and achieved **52/65 (80.0%)** precision with **52/117 (44.4%)** recall over reachable current names. It abstained on 104 jobs, including 46 of the 52 with an unwitnessed current name and 58 of the 117 with a current labeled position. The stricter validation target reduced coverage to **43/169 (25.4%)** and achieved **34/43 (79.1%)** precision. The evidence supports a coverage tradeoff and does not establish monotone test precision or a 90% guarantee.

| Held-out room | Jobs | Current named | Qualifying proposal | Always-sign fused correct | 80% target, correct / signed | 90% target, correct / signed |
|---|---:|---:|---:|---:|---:|---:|
| BigRoom | 71 | 49 | 41 | 31 | 22 / 30 | 19 / 27 |
| Kitchen | 21 | 15 | 14 | 11 | 7 / 7 | 5 / 5 |
| LivingArea | 23 | 14 | 14 | 10 | 8 / 11 | 2 / 2 |
| Office | 16 | 8 | 8 | 7 | 6 / 7 | 3 / 3 |
| SmallRoom | 38 | 31 | 25 | 16 | 9 / 10 | 5 / 6 |

Twelve requested names were unique to their held-out room. Across their 21 work orders, eight had a current labeled position and six had a qualifying blind proposal. Gallery-only retrieval declined all 21. The dated template gave five correct forced signatures and the 80% rule returned three correct signatures in three attempts. These subset counts are descriptive. The covered classes reuse the same YCB identities across rooms.

After seeing the primary results, we registered a batch diagnostic to give all competitors the same number of signatures in each held-out room. At the matched 65-signature budget, the number correct was 19 for old position, 34 for color, 23 for shape, 45 for earlier appearance alone, 42 for the other-room gallery, 51 for fusion without a negative class comparison, and 52 for full fusion. At the matched 43-signature budget the same counts were 17, 24, 17, 31, 29, 34 and 34. The full-reader's confidence was used to set each room's retrospective number of signatures. This comparator ranks all of a room's work orders as a batch. [Registered diagnostic](CONTROL_ADDENDUM.md)

## Blindness and independent checks

The observation extractor physically received 187 PCD files and 26 table files in an annotation-free source tree. We rebuilt the proposals after placing **374 malformed annotation files** into a matched copy of that tree. All **156 arrays** across the 26 scenes were identical. We then poisoned each outer held-out room's complete class library and current evaluator files. All 25 original ranking tables and all five sealed signature sets remained byte-identical. Each of the 21 dated dispatch lists was separately recomputed with the other visits' query cards inaccessible. A second current-mask evaluator used Python set intersections and squared-distance math to verify all 2,028 action outcomes, all 2,933 current candidate masks and the proposal-oracle totals. [Independent checks](independent_checks.json) · [Aggregate results and hashes](results.json)

All named targets and physical inter-visit movements were determined by the dataset authors. There was no closed-loop route intervention. A selector scanned every already recorded current support and made no claim about saved movement, reduced physical scanning, or absolute object absence. The dataset had previously been analyzed using annotations; the blind reader, rules, cohort and operating points for this new evaluation were registered before its scores. Current labels were used for other-room calibration where permitted and for held-out evaluation after signatures were sealed. The geometry extractor accepts the two publisher curvature-field spellings and packed RGB types found in 165 and 22 point-cloud files. The two encodings retain the same point stride and packed color bits.

## Reproduction

The scripts need Python 3.10+, NumPy, SciPy and Matplotlib. Download ObChange.zip, 1,054,606,853 bytes, MD5 76b5f6e899fe30d2d7830507e6d05410. The offline example below uses a scratch area for recovered original point values and masks. The checked-in JSON exhibits contain aggregate results, confidence cutoffs and hashes. Original geometry and reference point masks are excluded. [Publisher archive and data terms](https://researchdata.tuwien.at/records/y3ggy-hxp10) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
# From the project root
sha256sum -c studies/hsr_visual_witness/protocol.sha256
sha256sum -c studies/hsr_visual_witness/scoring.sha256
sha256sum -c studies/hsr_visual_witness/reader_implementation.sha256
sha256sum -c studies/hsr_visual_witness/control_addendum.sha256
cd studies/hsr_visual_witness
study_cache=/tmp/hsr-visual-fresh
mkdir -p "$study_cache"
export OPENBLAS_NUM_THREADS=1
python3 access.py /path/to/ObChange.zip "$study_cache"
python3 geometry.py "$study_cache/current_geometry" "$study_cache/candidates"
python3 rank.py "$study_cache/dispatch" "$study_cache/candidates" "$study_cache/library" "$study_cache/blind_rankings"
python3 decide.py "$study_cache/blind_rankings" "$study_cache/evaluation" "$study_cache/candidates" "$study_cache/sealed_decisions"
python3 evaluate.py "$study_cache" "$study_cache/results.json"
python3 independent_audit.py "$study_cache" "$study_cache/results.json" "$study_cache/independent_checks.json"
python3 error_types.py "$study_cache" "$study_cache/failure_types.json"
cmp failure_types.json "$study_cache/failure_types.json"
cmp results.json "$study_cache/results.json"
cmp independent_checks.json "$study_cache/independent_checks.json"
```
