# Which witness could the route actually cite?

Install this overlay in the published v2 repository and run **`python reproduce_route_witness.py`**. The default verification runs offline in a new scratch directory. Python 3.10, NumPy 1.26.4 and SciPy 1.15.3 suffice. The v2 source tree already contains the frozen visual observer and its source dependencies. A new motion simulator, image download or GPU is unnecessary. If the two directories are separate, use `python reproduce_route_witness.py --v2-base /path/to/patrol-v2.0.0`. The existing v2 commands retain their behavior. [Base repository and frozen tag](https://github.com/KylinGR/WSRLFU/tree/patrol-v2.0.0).

## Outputs and limits

The default runs the strict theoretical counterexamples, verifies the original prospective source/registry lock, fits both published rank rules on the released **378** calibration units, removes the old outputs before scoring **379** evaluation units, and recomputes the complete summary. It independently checks all 32 cutoffs, 128 family counts and 64 schedule tables. It also recovers the failure, service and reading-cost counts at all **1,002 integer caution levels** on both partitions for all four controllers. The per-level file uses change points: the value at an unlisted cutoff is the most recent listed count. Confidence intervals and all predeclared operating points are in `studies/reachable_rgb_handover/results.json`. `--json /new/summary.json` retains a machine-readable verification summary.

| Registered primary result | Result |
|---|---:|
| Visits with any bad report at a permitted handover | 13 / 379 |
| Supported replies | 882 / 2,274 |
| Supported positives | 40 |
| Definitely wrong / truth-indeterminate / withheld | 20 / 8 / 1,364 |
| Reading cost with stopping / full reading | 6,204 / 6,822 images |
| Paired supported-yield difference vs the full-inventory gate | +19.31 percentage points, 95% interval [17.06, 21.68] |
| Difference vs unrestricted-subset or answer-only gates | 0 percentage points for both |

These are new second videos drawn from visit IDs in the previous observer's calibration and evaluation groups. That earlier observer and its 700 fitting visits were frozen. The source is a handheld mobile RGB-D trajectory. The two eligible reporting opportunities AB and ABC and the questions are researcher-defined. A visual witness is each frame/class detector's actual top box. The on-board policy's scores do not use source depth or annotations. Separate offline references use Apple's annotations and time-aligned depth. Household identity, new physical motion and camera capture counterfactuals cannot be established from these replay outcomes. [Full independent report](studies/reachable_rgb_handover/INDEPENDENT_AUDIT.md).

## Post-evaluation sensitivity to changed visits

The default run also regenerates `studies/reachable_rgb_handover/drift_sensitivity.json` from the released numerical records. The three scenarios bound the number of arbitrary changes to calibration and evaluation visits. The rank moves up to guard against these changes. The table measures the resulting cost on the original, intact recordings, which allows a direct comparison at the three cutoffs.

| Assumed maximum changed visits (calibration, evaluation) | Guarded rank out of 378 | Cutoff | Supported replies / 2,274 | Visits with a bad report / 379 |
|---|---:|---:|---:|---:|
| 0, 0 | 369 | 950 | 882 | 13 |
| 1, 1 | 371 | 966 | 704 | 8 |
| 3, 4 | 375 | 977 | 544 | 6 |

The visit-count budgets are assumptions for a sensitivity calculation. No modified sensor recordings or measured deployment drift enter this table.

## Complete algorithm checks

Run `python reproduce_route_witness.py --full-graphs` to additionally enumerate all connected labeled graphs with two to five vertices under the registered costs and controllers. The reference computes exact visited-state shortest paths and checks 57,278 candidate minima over 181,232 budget cells. It compares two exact algorithms, one for trees and a blocker/terminal algorithm for general graphs. The same option reruns the seven tree scales and six non-tree controls. Hardware-dependent times can vary; numerical choices, costs and counts must match. The paper's original measured times stay in `studies/route_witness_audit/scales.json`. [Theorem and counterexamples](studies/route_witness_audit/THEORY.md) · [Experimental design and exact outputs](studies/route_witness_audit/REPORT.md).

## Preserving the random split

`studies/reachable_rgb_handover/registry.json` stores the exact author catalog keys and two ordered partitions, together with the 160-bit entropy drawn once from the operating system when the preregistration was created. Its published SHA-256 is `723725a561354cc369284ba72b994377c0a34fc026823617a3a65ed98d56f9d0`. That registry is the authoritative split. Store it and `freeze.json` together. The archived `register_new.py` is the original prospective implementation. The reproduction instruction is `python replay_route_registry.py`, which sorts the saved population and deterministically reapplies the saved entropy. It does not draw a seed. It compares the result byte-for-byte to the original lock. Use `--write-new-copy /new/path/registry.json` for an exclusive-create verified duplicate. The test uses Python 3.10's random-number implementation; the archived split also remains usable directly.

To independently reconstruct eligibility and both ordered partitions **from the author's source metadata**, run `python replay_route_registry.py --metadata /path/to/metadata.csv` in the merged repository. The official CSV must have SHA-256 `657020f2d1119220b5068176ffc7298a8585076468407b60d8f5e3e6223442ca`. Reconstruction checks the earlier enrollment, selects the second-lowest video ID for each eligible visit, reshuffles with the recorded entropy and requires an identical registry hash. The main runner accepts the same `--metadata` option, including when the v2 tree is separate. [Official Apple 3dod metadata](https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod/metadata.csv) · [Author acquisition instructions](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md).

## Numeric inputs, privacy and attribution

Each numeric visit contains three ordered reference signs per class, a Boolean pass/fail for the registered IoU≥.50 test, learned grades/signs and a missing-frame flag. It has a sequential key scoped to its partition. Its geometry cells carry only 0/1 for use by the frozen parser. Changing the IoU criterion requires upstream regeneration. These numeric files contain no RGB, depth, box coordinates, camera calibration, masks, room layout, GPS coordinates, household names, source video IDs or capture timestamps. The separate original registry contains public study/video IDs and the device's image-upright orientation used by the source loader. It contains no residential coordinates. Official retrieval and matching outcomes may permit relinking; no irreversible anonymity guarantee is claimed.

The saved aggregate geometric audits in `geometry-calibration.json`, `geometry-test.json` and `source_geometry_check.json` characterize the original source reprocessing. The default offline run begins after perception, at its recorded numerical outputs. `public_audit.json` is regenerated directly from the privacy-reduced inputs. `SHA256SUMS-ROUTE` lists every published overlay file. The two original study protocols and locks are distinct from this release manifest. Use the v2 notices for ARKitScenes, torchvision, and the authors' learned observer. No upstream images, masks, geometry, network weights or third-party repositories are distributed in this overlay. [Baruch et al., ARKitScenes](https://openreview.net/forum?id=tjZjv_qh_CE) · [Apple data terms](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE) · [Torchvision Faster R-CNN](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html).

## Optional regeneration from original RGB, depth and labels

To begin with source imagery rather than published sufficient statistics, obtain the public data under Apple's terms and the visual networks through torchvision. Use a private writable workspace. The original run used torch 2.6.0, torchvision 0.21.0, scikit-learn 1.7.0, joblib, NumPy, SciPy, Pillow and an RTX 4090. See the v2 learned-observer instructions for the original network identifiers and weight hashes. The inherited observation model is one of our trained artifacts, validated by its 64-character hash inside `freeze.json`. The runner copies it from the v2 release into the scratch tree. It never retrains the visual heads.

```bash
python reproduce_route_witness.py --prepare-source /path/to/new-private-workspace
cd /path/to/new-private-workspace/studies/reachable_rgb_handover
python register_new.py verify
python acquisition.py acquire calibration
python acquisition.py views calibration --device cuda:0
python acquisition.py values calibration
python evaluate_routes.py calibrate
python acquisition.py acquire test
python acquisition.py views test --device cuda:0
python acquisition.py values test
python evaluate_routes.py test
python audit_routes.py --full --reference-dir /tmp/semantic-reachable-rgb-features
```

The original acquisition wrapper uses paths under `/tmp/semantic-reachable-rgb-*` for local caches. Use a private machine or container to isolate them. It retrieves one complete registered second recording per eligible visit and selects native RGB, depth, intrinsics and poses near 20%, 50% and 80% of usable time as specified in the protocol. For an exact comparison after source reconstruction, compare the regenerated calibration_packet.json and results.json with the immutable published copies. The separate independent checker verifies the regenerated decision and risk calculations using the local inputs. Device kernels, archive revisions and future library versions may affect raw scores. A full original-input reconstruction creates sensitive local files. To derive only the public numeric fields afterward, run `python minimize_route_inputs.py /new/numeric-directory` in that private study directory. The public release keeps the original prospective registration and frozen model fixed throughout.
