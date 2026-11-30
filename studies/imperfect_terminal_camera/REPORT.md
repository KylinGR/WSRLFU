# Does postponing one model entry survive wrong camera signatures?

Three of four calibrated confusion rows certify the full planner's initial motion when mistakes cost 180 seconds, omission costs 90 seconds and the drum prior is 7/8. One class receives **zero correct signatures** at this operating point. The certificate preserves what the chosen empirical model would do, including its mistakes and its allocation of service between classes.

## Where the errors come from

These are the existing onboard RGB exposures from a simulated two-floor Go2. The physics, shelf occlusion, source-pixel eligibility, routes and motion times belong to the original native runs. Six fixed image-processing profiles simulate global color cast, blur, reduced resolution and veiling glare after the terminal exposure. Each profile applies to the same frame regardless of its class, location or measured outcome. The inspection controller receives the frozen camera reader's outputs and its purchased view history. The profile itself is hidden in the primary condition. The study uses the designed six-profile mixture, with equal weights, and does not estimate its prevalence in deployed cameras.

Four separate development layouts supplied 16 terminal images for choosing the transforms. The new sensor measurement was locked before processing the 18 calibration layouts. Training and all assessment policies were locked before processing the original 60 test layouts with this sensor. The 18/60 division and its clean-camera outcomes were previously known. This is a prospective measurement and assessment on reused exposures.

On 18 calibration layouts crossed with two wings and cargos, each class had 72 qualified lower-source exposures and 18 qualified upper-source exposures. Multiple routes can reach the same source. The six transformed camera observations per exposure remain linked. The lower station includes both direct and lateral-descent routes.

| Source | True class | Candidate carton | Candidate drum | No candidate |
|---|---|---:|---:|---:|
| Lower | Carton | 360 | 72 | 0 |
| Lower | Drum | 72 | 360 | 0 |
| Upper | Carton | 81 | 18 | 9 |
| Upper | Drum | 18 | 81 | 9 |

The full and selective planners can accept a reported named candidate or decline. They cannot rename it. A candidate also needs a physical opportunity to observe the cargo. Missed signatures cost 90 and erroneous signatures cost the full 180. In the primary condition the value of the policy at a source, averaged over both classes, can always be bounded by the cost of declining. The conditional loss for true cartons in the actual test was **105** at each source, which exceeds that bound for the aggregate. Correct and wrong signatures, omissions and elapsed time were counted separately.

## Measured consequences

The partial controller opened upper/drum, lower/drum and upper/carton. Lower/carton remained unread throughout. The quantity is a model entry deferred, not a cargo category absent from the published calibration archive. The full planner and a separate path-specific empirical controller both bought the lateral view, waited at the upper source for an open view, descended for a closed view and made the same terminal choices as the partial controller on every held-out replay. Independent upper and lower action-value intervals required all four entries. The certificate applies to the registered frozen empirical model. The deployment risk depends on the population, transport of the detector across routes, and the designed optical mixture.

| Held-out outcome | Count in crossed design | Rate weighted to 7/8 drum | Layout bootstrap 95% interval |
|---|---:|---:|---:|
| Correct sourced signature | 569/1,440 | 69.149% | 68.420–69.757% |
| Wrong signature | 120/1,440 | 2.083% | 2.083–2.083% |
| Omission | 751/1,440 | 28.767% | 28.160–29.497% |
| Motion time | 60 layouts | 46.350 s | 46.315–46.384 s |
| Motion plus priced outcome | 60 layouts | 75.991 s-equivalent | 75.432–76.629 |

Within 720 true-carton replays, the system signed 120 as drums under the green cast and omitted 600. Within 720 true-drum replays, it correctly signed 569 and omitted 151. The same source-aware policy declined the 120 wrong carton candidates produced by amber illumination on true drums. This exposure imbalance matters when interpreting the aggregate. Each layout has one wrong-cast profile for every carton/wing combination, so the design produces a constant within-layout weighted wrong rate.

For the 60 complete layouts, the full and path-specific rules had paired loss differences of exactly zero against the partial policy on every layout. The 95% paired layout interval is [0, 0] for this realized comparison. Pricing every eligible named candidate on the same paths cost an additional 4.281 [4.203, 4.359] s-equivalent. Taking the direct pass and returning no answer cost an additional 17.488 [16.875, 18.050]. The descriptive percentile bootstrap used 20,000 whole-layout resamples within the three floor heights. It conditions on the fitted 18 layouts, class prior, and the fixed profiles.

Changing the prior or the observation changes the conclusion. With equal class priors and wrong price 180, all four rows were required, with 1,135 correct, 240 wrong and 65 omitted. Raising that equal-prior price to 360 led both controllers to pass and omit on every replay. Giving the controller the profile identity at 7/8 and price 180 yielded 1,015 correct, 120 wrong and 305 omitted, a weighted cost of 69.022. On the clean-frame reference at the primary prices and prior, two rows certified the first motion and all 240 selected physical worlds signed correctly. This new uncertainty model permits wrong observations even when a known clean row happens to be perfect. All 18 settings appear in the results file.

The independent audit reconstructs the raw calibration counts, checks 144 source extrema using a dual finite-game linear program, checks the 16 possible information subsets at the motion root with general competing-policy linear programs, and scores the held-out outcomes by directly computing the empirical posterior on each named symbol. Largest numerical discrepancies were 3.6e−15 for the source extrema and 7.2e−15 for root regret.
