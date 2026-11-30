# Purchased RGB evidence on ARKitScenes

At the preregistered nominal 95% level, the provenance-calibrated writer published 20 answers across all 546 issued jobs. Fourteen had a correct answer and a qualifying witness in a purchased image. Four named the correct frame but their actual cited box was unsupported; two gave the wrong answer. The remaining 526 jobs received no answer. **Six of 91 held-out visits (6.59%) had at least one unlicensed declaration**, above the nominal 5% target on this particular split. Only 2.56% of assigned jobs received a licensed answer, and 6/20 published answers were unlicensed. These numbers exclude any claim of general high coverage, low conditional risk among publications, or superior supported yield over a raw-joint gate at the primary operating point.

The catalog contains 182 enrolled Validation visits, 91 for calibration and 91 for evaluation after excluding the cross-fold visit. The three RGB frames per visit are recorded handheld views with temporally matched depth and pose; these are not autonomous robot traversals. Six questions per visit ask for the earliest or latest of the three images with a qualifying visible chair, sofa or toilet, or none. A valid named answer must preserve its actually proposed, class-matched box at IoU≥.50 against an independently derived Apple-cuboid/depth reference and the required earlier negative evidence. The reference is a registered geometric proxy. It cannot establish the contents of an entire dwelling or distinguish all occluders inside annotated cuboids.

## Primary held-out result

All rows use the same pretrained RGB outputs, writer, workload, visit split and priority-ordered early-stop rule. Column “true without proof” counts physically correct named answers lacking their required evidence under the reference. “Unknown truth” means the emitted answer was one possible value under partially determinate labels. “Unlicensed visits” counts a visit once if any emission across the six jobs and all eight purchased-frame subsets was unlicensed. Complete-group results are independent of the number of queries ultimately requested.

| Calibration target | Level | Supported | True without proof | Wrong | Unknown truth | No answer | Unlicensed visits | Frames purchased per job |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No calibration | .00 | 428 | 13 | 94 | 11 | 0 | 51/91 | 2.68 |
| Answer truth | .88 | 15 | 4 | 3 | 0 | 524 | 7/91 | 1.00 |
| Truth and actual proof | .93 | 14 | 4 | 2 | 0 | 526 | 6/91 | 1.00 |
| All raw sign/location claims | .96 | 14 | 4 | 1 | 0 | 527 | 5/91 | 1.00 |

The truth-only target had three visits with an unverified answer, compared with seven visits containing an unlicensed statement at its own threshold. The provenance target had two visits with unverified truth, compared with six with an unlicensed statement. All four primary correct-but-unsupported declarations were earliest-chair jobs with a reference-positive frame. Their detector scores were .9771, .9994, .9761 and .9658, but their cited boxes had IoU only .4255, .0957, .0732 and .3296, respectively. The most confident example was frame 41159538_39689.828. Thus global answer correctness misses physical evidence errors in both methods. The provenance gate and the more conservative raw gate produced **the same 14 supported answers in aggregate** at the primary operating point. The uncalibrated policy had by far the most supported answers and also many more unlicensed visits. No overall utility optimum follows without prices for incorrect declarations, unresolved jobs and read cost.

The evaluation detector processed all 273 held-out images for all three classes. Of the 819 image/class reference fields, 96 were positive, 714 negative and nine indeterminate (41/230/2 for chair; 42/225/6 sofa; 13/259/1 toilet, in positive/negative/indeterminate order). There were no missing detector inputs. All enrolled visits are included. The twelve extra Training development visits contributed no calibration ranks or evaluation outcomes.

## Preregistered sensitivities

| Nominal family risk | Target | Level | Supported / published / 546 | Unlicensed visits / 91 |
|---:|---|---:|---:|---:|
| 10% | Answer truth | .66 | 27 / 48 / 546 | 19 |
| 10% | Actual proof | .86 | 18 / 25 / 546 | 7 |
| 10% | All raw fields | .89 | 15 / 22 / 546 | 7 |
| 20% | Answer truth | .51 | 31 / 59 / 546 | 23 |
| 20% | Actual proof | .59 | 28 / 53 / 546 | 21 |
| 20% | All raw fields | .71 | 24 / 43 / 546 | 18 |

At nominal 10%, the provenance gate returned three more supported answers than raw calibration at the same observed family-error count. At nominal 20%, it returned four more supported answers and also had three more unlicensed visits. Those comparisons are operating-point specific.

All nine calibrated thresholds exceeded .50, the maximum evidence score allowed for a negative RGB nondetection by this design. **Every calibrated publication was consequently positive in the first priority frame.** A negative or unknown reading in this first frame could not establish the required prefix of later named answers. Under every calibrated target, priority-order stopping purchased 546 individual job-frames in total; fixed chronological stopping used 1,092 and forced complete acquisition used 1,638. All three schedules produced exactly the same answers and cited frames per job. Forced acquisition cost two extra frame reads per job without creating further supported service. This is a consequence of the frozen sensor gate and priority contract, not evidence that one image generally suffices. The uncalibrated rule purchased 1,462/1,553/1,638 job-frames across the same schedules and reported 398 none answers out of 546.

## Interpreting the rank guarantee

For 91 calibration visits, the primary cut is rank 88 out of 91 scores. Over the random registration split and an additional uniformly selected held-out member of this fixed catalog, a method's probability of violating its **own** target is bounded by 4/92 = 4.35%. A single realized test fraction may exceed 5%. As a separately labeled, post-result finite-catalog check, catalog_randomization.json analytically integrates the exact multivariate-hypergeometric probabilities over all 91/91 splits of the same 182 visits. For the provenance target, the expected held-out visit error fractions were 4.04%, 9.26% and 19.24% at nominal 5%, 10%, and 20%. At nominal 5% the central 95% random-split range of error counts was 0–10/91; 36.02% of possible splits exceed 5%. The study neither adjusts nor replaces its registered split. This calculation conditions on the now-known full catalog, does not estimate uncertainty about other houses, and is not a confidence interval about this single split. For per-house future deployment the exchangeable units must be distinct houses from that population; this data set does not support that inference solely from visit IDs.

## Independent checks

- All 194 visit identities (including 12 development), calibration/evaluation roles and 582 ordered frame IDs matched the prospectively registered video selection and exact timestamp triples in the independently stored source manifests. All 546 formal frames matched.
- The exhaustive evaluator enumerated 8 subsets × 6 questions per visit at 102 thresholds. An independent algorithm examined only the lifelong unique full-record priority prefix; it reproduced all 546 formal entrance scores (three targets ×182 visits) and all 27 held-out family error counts at the three nominal levels.
- Inputs have SHA-256 `46bc11e4c9cd0652211a0ece88f67c1a859bb9b49bb9107a770f2fc68c7822c4`. Source hashes, raw record outputs, selected evidence and full denominator tables are in lock.json, evaluation.json, visit_scores.json, decisions.jsonl.gz, prefix_audit.json and frame_source_audit.json. The separate exact split calculation is in catalog_randomization.json.

From this directory the scoring and independent checks can be rerun with Python 3.10+:

    python3 freeze.py verify
    python3 evaluate.py visit_records.jsonl --out .
    python3 ../provenance_risk/arkit_audit.py visit_records.jsonl .
    python3 ../provenance_risk/catalog_randomization.py visit_scores.json catalog_randomization.json
    python3 ../provenance_risk/arkit_frames.py visit_records.jsonl registry.json /path/to/source-manifest-root frame_source_audit.json

The frame check only requires each selected video's small source.json manifest. It does not need raw home imagery.
