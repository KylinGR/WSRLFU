# Official-source audit and observed decision changes

After protocol release, an independent implementation used Apple's original pose, intrinsics, depth-to-world and annotated-box routines at commit 474aaa83d7b1c9080619d8485de2d7c885c01fc5. The two official Validation halves each contain 91 distinct registered visit IDs, 273 RGB/depth exposures, and 819 frame–class judgements. All 2,002 selected source members matched their saved cryptographic digests. Each published operational class sign, enlarged-cuboid rectangle, and possible-projection flag was independently recovered. Across the two halves, 65,028,096 point–box tests showed zero disagreement for the original unexpanded cuboids. The maximum difference in recovered world coordinates was 1.07 × 10⁻¹⁴ m. This verifies the computational treatment of source geometry. It does not verify the identity of individual pixels on an occluder, source labelling completeness, or household-level independence. [Apple's original utility](https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/threedod/benchmark_scripts/utils/tenFpsDataLoader.py)

| Formal partition | Visits | Source-positive frame/classes | Source-negative | Indeterminate | Median time from first to third exposure |
|---|---:|---:|---:|---:|---:|
| Calibration | 91 | 80 | 725 | 14 | 40.300 s |
| Held-out evaluation | 91 | 96 | 714 | 9 | 41.401 s |

The six questions per visit represent earliest and latest occurrences among three registered timestamps, for three object classes. Published operating thresholds at 5% nominal risk were 0.88 for truth calibration, 0.93 for provenance calibration and 0.96 for joint raw-field calibration. The score encoding assigns at most 0.50 evidence to a negative detection. Consequently all three calibrated procedures read exactly one frame per query on the priority-ordered schedule. A sufficiently strong detection in that frame issues an answer; a weaker observation ends in abstention, since the registered priority certificate cannot be completed. The uncalibrated procedure read one, two or three frames on 62, 52 and 432 questions, respectively. These results establish a measurement about purchased visual evidence on actually recorded handheld views. They do not identify a calibrated mobile robot controller that decides to revisit a physical location.

Exactly two of the 546 primary answers changed between truth-only and provenance calibration. Both are listed, so the illustration accounts for every changed report.

| Held-out visit | Question and purchased observation | Truth-only report | Provenance-calibrated report |
|---|---|---|---|
| 422018 (video 42446137) | Latest chair; C detector 0.906803. The source classified all three timestamps negative. | C, wrong | Unknown |
| 422022 (video 42445966) | Latest sofa; C detector 0.897823, positive geometry, box IoU 0.55278. | C, supported | Unknown |

The provenance rule removed one false report and one supported report. It retained four correct answers with unsupported localizations. The first such case in registry and then query order is visit 483966 (video 48018956), earliest chair. The earliest frame was source-positive. All three calibrated procedures issued that frame on a score of 0.977057; box overlap was 0.42552, below the locked 0.50 threshold. The distinguishing contribution of the provenance audit here is that it can detect a correct named answer with a poor witness. The stricter operating point did not repair this case.

For replication, run reference_audit.py separately on calibration and test as described in ARKIT_AUDIT.md, saving each stdout to semantic-arkit-calibration-geometry.json or semantic-arkit-test-geometry.json in a chosen directory. Then run field_example.py with that directory as --geometry-dir and the original local frame cache as --cache. The machine-readable held-out summary is in heldout_audit.json and includes all decision examples above, class counts, source spans and both independent audit results. No residential imagery is embedded in these files.
