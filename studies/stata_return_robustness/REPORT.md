# Can registration alone erase the nine observed differences?

In the fixed-map primary sensitivity test, six of the nine original pairs retained opposite first-supported readings for every allowed per-beam translation up to 3 cm and yaw up to 0.25°. Of the 94 original equal pairs, 84 retained the same first-supported values on both visits. Thirteen of the 103 nominally paired fields lacked a sufficient two-visit certificate. Those thirteen are unresolved by the bound; this calculation supplies no specific perturbation that changes them. The nine are physical range observations from differing viewpoints. Their latent causes remain unidentified.

The source authors estimate typical registered pose accuracy of 2–3 cm. They supply neither a per-observation guarantee nor a distribution or yaw limit. We chose the yaw and range boundaries as sensitivity conditions. A common rigid displacement of the complete coordinate frame, including the work-order coordinates, leaves relative readings unchanged. The table instead allows different poses on the two visits and even separate translations and rotations on each beam; it includes a fixed relative alignment bias as a special case. See the [data authors' accuracy statement](https://projects.csail.mit.edu/stata/groundtruth.html) and [original dataset paper](https://people.csail.mit.edu/kaess/pub/Fallon13ijrr.pdf).

| Beam origin / yaw | Target and range treatment | Certified original-side fields / 280 | Certified return-side fields / 280 | Original equal pairs retained / 94 | Original opposite pairs retained / 9 | Both original witness intervals guaranteed, opposite pairs / 9 |
|---|---|---:|---:|---:|---:|---:|
| Nominal | Fixed map, recorded ranges | 118 | 180 | 94 | 9 | 9 |
| 1 cm / 0° | Fixed map | 118 | 176 | 92 | 9 | 5 |
| 2 cm / 0.10° | Fixed map | 115 | 170 | 90 | 7 | 3 |
| 3 cm / 0.25° | Fixed map (primary) | 112 | 161 | 84 | 6 | 2 |
| 3 cm / 0.25° | Fixed map, ±1 cm range | 107 | 160 | 81 | 4 | 1 |
| 3 cm / 0.25° | Initial anchor independently uncertain | 97 | 147 | 71 | 2 | 1 |
| 5 cm / 0.50° | Fixed map | 100 | 146 | 74 | 2 | 1 |
| 5 cm / 0.50° | Uncertain anchor and ±1 cm range | 66 | 106 | 55 | 0 | 0 |

All 280 work-order fields were included. At nominal registration, 15 had only an initial receipt, 77 only a return receipt and 85 neither. No originally single or unresolved pair became fully certified merely by introducing a registration uncertainty envelope at the same measurement threshold. Time and label are distinct. A robust first value may be established at a slightly later guaranteed interval, provided an earlier opposite reading is excluded. Conversely, the original interval may remain guaranteed while a potentially earlier opposite witness prevents proving the first value.

| Recording | Anchor percentile, placement, direction | Original → return | First values robust at primary | Both original intervals robust at primary | Scanner separation / target-view angular separation |
|---|---|---|---|---|---|
| Jan 28 12:38 | 50%, 2 m, right | surface → clear | yes | yes | 2.11 m / 33.0° |
| Apr 03 07:28 | 30%, 4 m, left | clear → surface | unresolved | yes | 2.46 m / 14.4° |
| Apr 03 07:56 | 30%, 2 m, right | surface → clear | unresolved | unresolved | 0.70 m / 19.4° |
| Apr 04 07:15 | 30%, 2 m, forward | clear → surface | yes | unresolved | 8.50 m / 114.3° |
| Apr 04 07:15 | 30%, 4 m, forward | surface → clear | yes | unresolved | 14.70 m / 100.5° |
| Apr 04 07:15 | 90%, 2 m, left | surface → clear | yes | unresolved | 3.86 m / 64.7° |
| Apr 04 07:41 | 30%, 2 m, right | surface → clear | yes | unresolved | 1.49 m / 39.7° |
| Apr 04 07:41 | 50%, 2 m, right | surface → clear | unresolved | unresolved | 4.09 m / 78.5° |
| Apr 06 11:52 | 10%, 2 m, forward | surface → clear | yes | unresolved | 6.14 m / 91.4° |

View contrasts use the scanner coordinates at the ends of the two original confirming intervals. The angle is between the two directions from the fixed target to the sensor. For the two strongest surviving pairs under independent anchor error, the angle differences are 33.0° and 114.3°. Scan angle and partial occlusion remain relevant even with perfect pose labels: an opaque surface along one portion of a disk may be hidden by a foreground edge from another viewpoint while three other beams traverse different parts of the disk. A recorded label of clear requires three through-beams and no endpoints in the disk. It does not assert that every point inside the disk was empty.

At the primary perturbation, changing only disk radius to .15 or .25 m left 2/9 or 7/9 original opposite pairs guaranteed. Requiring two or four beams left 6/9 or 4/9. Varying the far-boundary margin to .20 or .30 m gave 5/9 or 6/9. The total number of first-value pairs certified across all fields in these six alternative specifications was respectively 84, 88, 92, 87, 89 and 90. These are changes of observation definition, which can change its first eligible timestamp; they are not independent replications.

The nominal calculation reproduced all 560 original presence/value slots and the earliest recorded completion of every one of the 298 supported receipts. A separate Cartesian implementation applied 29,256 allowed transformations to actual recorded beams at all 298 original receipt-ending instances (frame timestamps may be shared) plus 126 predetermined probes; every claimed definite outcome and every possible-state enclosure passed. Applying the same global rigid transformation to sensors and targets left 424 exact reported states unchanged. These numerical checks complement the continuous bounds in BOUND.md.

The experiment bounds how much registration error alone can affect an *observation label*. Different views can reveal different subsets in a static, partially occupied disk. Scan height/tilt changes, beam calibration outside the specified envelope, occlusion, physical contents and actual registration errors are not separately measured. No probability of environmental change can be calculated from the six certified oppositions.

Reproduce from the verified MIT source files with `python3 studies/stata_return_robustness/run.py --raw /tmp/semantic-stata-return` and `python3 studies/stata_return_robustness/audit.py --raw /tmp/semantic-stata-return`. The frozen registry precedes the sensitivity outputs. Per-field results retain the earliest definite and possible receipt time of each value on each leg for every operating point.
