# Do correct visual reports have support in the cameras the robot chose to inspect?

On three held-out households, a policy trained to answer correctly issued 224 correct answers about whether the robot's four cameras saw a registered chair. Only 43 answers had the required support in the purchased views. In 169 cases the observer asserted a true four-camera negative after inspecting fewer than four views. In 12 further cases a chair was present somewhere in the registered views, but the cited detection lacked a matching chair annotation. The same policy made 90 wrong reports, left 23 unknown, and issued 78 reports on jobs whose source truth was indeterminate. These numbers measure the operational gap between correct guesses and inspected facts under the registered task semantics.

Selecting the next view adaptively did not improve overall evidence loss relative to the strongest fitted fixed order. With an option to decline the entire inspection, both fitted observers declined all 415 jobs. In the supplementary condition with a mandatory navigation-camera preview, both produced 133 supported answers. Dynamic ordering made 28 errors and fixed ordering made 27.

## Observations and reference

A real mobile platform carried four RGB-D cameras covering approximately 180°. Each of the tested packets contains four archived RGB frames with distinct orientations. The decision is whether to inspect an additional image after seeing the frozen Faster R-CNN visual outputs from the images already inspected. Controller inputs comprise camera orientation, fitted weights and purchased-score bins. Cameras and hardware motion had already been recorded. Costs are image-processing counts with explicit terminal prices. The detector was run offline, with no gold-mask access. [Original collection](https://journals.sagepub.com/doi/10.1177/0278364917695640) · [Camera rig and calibration](https://mapir.isa.uma.es/robothome-dataset/) · [RGB and labels](https://zenodo.org/records/3901564) · [Frozen visual model](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

Fitting used 317 quartets from Alma and Anto. All three remaining houses contributed 415 quartets (1,660 actual images). The median four-image exposure span was 78 ms, with 95th percentile 134 ms and maximum 146 ms. The original recording IDs in each job are recoverable. A camera positive requires a qualifying author chair mask; a positive report also requires the purchased box and source mask's bounding rectangle to overlap at IoU ≥0.30. A registered negative requires no chair-mask pixels and ≥25% annotated coverage in every field. Thin, tiny and poorly covered fields can leave the reference indeterminate. All 415 jobs contribute to loss. There were 142 determinate-positive, 194 determinate-negative and 79 indeterminate jobs. The masks come from the authors' annotated reconstruction and projection, with possible omissions or misalignment.

| Held-out household | Recorded rooms or room visits | Visits with eligible quartets | Four-camera blocks | Retained | Positive | Negative | Indeterminate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pare | 10 | 10 | 2,560 | 236 | 87 | 112 | 37 |
| RX2 | 4 | 4 | 934 | 88 | 17 | 34 | 37 |
| Sarmis | 44 | 3 | 1,336 | 91 | 38 | 48 | 5 |

Sarmis had 169 incomplete device blocks, 1,073 exceeding 150 ms and 3 below the one-second separation rule. Only three of its 44 recordings contributed any jobs. In the other houses the one-second separation accounted for every exclusion. Household-level means have three units. Frames within the same room and trajectory are correlated.

## All jobs, with the originally registered prices

Costs per report are 20 for a wrong or unsupported claim and 6 for a deliberate unknown or an indeterminate reference; every purchased image adds 1. Loss gives equal weight to the three households. Counts and mean reads in the table pool the individual jobs.

| Observer | Mean reads | Supported | Correct, unsupported | Wrong | Unknown | Reference indeterminate, issued | Mean household loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic or fitted fixed order with stopping | 0.00 | 0 | 0 | 0 | 415 | 0 | 6.000 |
| Always unknown | 0.00 | 0 | 0 | 0 | 415 | 0 | 6.000 |
| Best single view and fitted stop | 1.00 | 0 | 0 | 0 | 415 | 0 | 7.000 |
| Buy four and use fitted reporting | 4.00 | 175 | 2 | 51 | 114 | 73 | 9.529 |
| Best fitted threshold and order | 3.40 | 236 | 21 | 79 | 0 | 79 | 9.668 |
| Optimize ordinary truth, allow early negative | 1.24 | 43 | 181 | 90 | 23 | 78 | 15.513 |

A strong threshold policy does recover useful partial information. In its 115 early positive reports, 71 had a matching chair in the cited image, 11 were correct about the quartet but unsupported by their cited box, 29 were wrong and four had indeterminate source truth. At the single-field level, 171 boxes exceeded the 0.90 detector score: 99 matched a qualifying registered chair, 70 were unmatched in determinate views and two had indeterminate reference. Confidence and source agreement are distinct measurements.

## Fitted conditional inspection after a mandatory front view

The training-side degenerate policy motivated a prospective supplement. Its protocol and fitted tables were locked before any held-out image, mask, score or result was opened. All matched methods here receive and pay for the same forward-facing camera. After seeing it, the dynamic policy sometimes chose different camera orders. Among 255 decisions to make a third purchase after observing the forward and +45° views, 190 chose −90° and 65 chose −45°. This shows genuine dependence of the replay decision on purchased detector observations.

| Observer | Images per job, pooled | Supported | Correct, unsupported | Wrong | Unknown | Reference indeterminate, issued | Mean household loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic | 2.86 | 133 | 0 | 28 | 188 | 66 | 7.965 |
| Fitted fixed order with identical stopping | 2.86 | 133 | 0 | 27 | 189 | 66 | 7.914 |
| Buy all four | 4.00 | 175 | 2 | 51 | 114 | 73 | 9.529 |
| Stop unknown after the front image | 1.00 | 0 | 0 | 0 | 415 | 0 | 7.000 |

For both conditional planners, 131 of the 133 supported reports were complete four-camera negatives and two were complete four-camera positive reports. Neither produced an early supported positive. Dynamic minus fixed mean loss was −0.008 in Pare, +0.170 in RX2 and −0.011 in Sarmis. Thus the prospective all-three-homes improvement criterion failed. A service quota would be a different decision problem. The room recordings support comparisons of image-reading policies along those logs. They provide no action counterfactual for hardware camera capture, navigation or robot motion.

## Source and numerical audit

An independent implementation re-parsed the original device and timestamp records, reconstructed all selected held-out quartets, validated all 1,660 original RGB byte hashes, decoded all 1,660 original masks in their native orientation, and replayed every primary action from purchased-score bins only. Every provenance-category count, read count and primary pooled loss agreed. Detector weights have SHA-256 dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf. Full support and 10/40-price sensitivity outputs are in results.json; the same frozen actions were used.

The authors' Zenodo v1 deposit metadata says CC BY 4.0. Each original archive LICENSE says GPLv3 and asks commercial users to contact the authors. The replication material contains self-written procedures, numerical derivatives and source references. Retrieve original residential RGB, masks and model weights from their respective publishers. [Original deposit](https://zenodo.org/records/3901564) · [Authors' data-access tools and mask decoding](https://github.com/goyoambrosio/RobotAtHome2)
