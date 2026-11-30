# One independent test of the incremental value of an image-conditioned continuation

On 480 new simulation layouts, the one registered primary effect (blind continuation minus image-conditioned signed loss) was **1.759 seconds per job**, with a two-sided 99% paired layout-bootstrap interval **[1.142, 2.230]**. The prespecified test supports a positive mean benefit from using the side image under this registered signed-receipt distribution.

The prior study, on 72 separate layouts, measured 1.231 seconds [−0.223, 2.184] using its 95% interval and failed its joint criterion. Its observations motivated the sample size of this replication. Neither study contributes observations to the other's estimate. Both were scored once at their respective fixed endpoints; the original solver, class prior, pre-release front/side sensor, errors, abstention costs and six trajectory options are unchanged. A new draw fixes the underlying hardware/optics distribution and varies only seeds and the assignment frequencies in the prespecified layout cycle.

All 11,520 native trajectories crossed 480 layouts with two cargo types, two release notices and six measured physical branches. The fitted controller selects one of those branches per job. Each policy therefore has 1,920 raw outcomes, versus 480 independent sampling units. Loss weights each realized type pair 7/8 drum and 1/8 carton. Mean motion, turning, waiting, carried elevator travel and required return are charged in simulator seconds. A correct supported item costs zero extra, abstention 90, and an erroneous or unsupported signed item costs 180. Truth-only forecasting has the same costs for error/abstention and credits unsupported correct reports.

| Frozen policy | Mean priced loss | Mean elapsed seconds | Supported | Correct unsupported | Wrong | Unknown | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_signed | 70.655 | 54.530 | 1576 | 0 | 0 | 336 | 8 |
| blind_side_signed | 72.414 | 56.758 | 1586 | 0 | 0 | 326 | 8 |
| masked_side_signed | 72.414 | 56.758 | 1586 | 0 | 0 | 326 | 8 |
| no_side_signed | 83.087 | 52.712 | 1272 | 0 | 0 | 640 | 8 |
| forced_side_signed | 70.952 | 54.827 | 1576 | 0 | 0 | 336 | 8 |
| forced_masked_signed | 72.723 | 57.067 | 1586 | 0 | 0 | 326 | 8 |
| pouct512_signed | 83.087 | 52.712 | 1272 | 0 | 0 | 640 | 8 |
| pouct4096_signed | 72.414 | 56.758 | 1586 | 0 | 0 | 326 | 8 |
| info_item_signed | 70.655 | 54.530 | 1576 | 0 | 0 | 336 | 8 |
| info_full_signed | 82.850 | 51.538 | 1252 | 0 | 0 | 660 | 8 |
| exact_forecast | 49.012 | 32.863 | 584 | 661 | 661 | 6 | 8 |

Forcing the same side movement in both arms yielded a descriptive mean and 99% interval of 1.771, 1.153, 2.242 seconds for masked minus observed. Denying side motion gave 12.433, 11.690, 13.022 seconds relative to the exact side-available control. The second comparison combines new physical position with new visual feedback, and is a different estimand from the primary comparison. Forecasting and signed receipts selected different first movements in 50.00% of matched jobs at 7/8 and 0.00% at balanced prior. The additional policies and historical subgroups are descriptive.

| Release lead | Front berth symbol | Raw jobs | Blind minus adaptive, seconds [secondary 99% interval] |
|---|---:|---:|---:|
| 31 s | 0 | 644 | 5.245 [3.398, 6.648] |
| 31 s | 1 | 316 | 0.000 [0.000, 0.000] |
| 8 s | 0 | 644 | 0.000 [0.000, 0.000] |
| 8 s | 1 | 316 | 0.000 [0.000, 0.000] |

Class-pair checks obtained identical front images in 5,736/5,760 class pairs, identical side images in 2,868/2,880, and identical entire native motions and events in 5,760/5,760. We recomputed 36,376/36,376 purchased RGB digests and 36,376/36,376 sensor features from pixels. Early cameras and loads met the sealed-shed bounds and had no target-mesh pixels in 28,728/28,728 views. Positive-contact elevator travel was observed on 11,520/11,520 routes. Native locomotor completion was 11,470/11,520. Every physically purchased cross-type front and side image pair was identical; 24 prospective front pairs and 12 prospective side pairs had no paired exposure because of motor/turn failures. The original log for every attempted trajectory is included. The audit retains counts and the first 40 flagged checks. Two layouts (168 and 252) failed all six branches in each cargo/schedule crossing; layout 471 additionally failed on two direct-descent paths. All 50 failed paths reached the native unstable-pose/corridor check. Eight failures in the selected primary policy remain in its 1,920-job denominator.

This registered distribution has designed visual markings, custom shelf arrangements and limited actions. Cargo twins have identical full-resolution early photographs within a fixed layout. Different rack layouts sharing the same binary front symbol can still differ in peripheral RGB; a richer full-frame observer could predict the side cue. The precision estimate applies to the registered common sensor interface and cannot establish performance on unseen buildings or hardware deployments. No further samples were appended to either cohort. The public dataset includes every native PNG, episode log and physical trajectory in six optional 80-layout blocks, alongside a smaller offline numerical replay.
