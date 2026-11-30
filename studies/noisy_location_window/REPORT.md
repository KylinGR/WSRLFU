# How wide is the location effect?

This secondary analysis uses the R12 simulator's stored motor branches and extends the two-station decision model. The only originally prespecified motor hypothesis was the four simultaneous signs at p=4.8844%. These broader ranges were specified after that result was known. The fit and former test landscapes remain separate; reweighting neither creates new robot runs nor validates a general real-building tariff.

## Conditions for a new semantic question

The complete distribution can be reduced to two interpretable numbers for a question that is initially unresolved. h_A and h_B are the probabilities that a complete verified reading from the individual station satisfies the requested answer and all mandatory receipt requirements. The exact conditions in THEORY.md handle arbitrary finite-valued symbols and a specified joint law, heterogeneous early and late prices, and independently erased early readings with exact late recovery. When B is incapable of certifying a question by itself, split raw and that question have the identical start-minus-pass margin a_A−pα_A(K+b_A). They cannot exhibit opposite recommendations on the split route. This includes a prioritized report requiring A's original measured severity.

Independent enumeration of observations, routes and choices matched all 10,800 scalar first-action values in 2,700 preregistered symbolic cases; maximum absolute discrepancy 3.56×10⁻¹⁵. The full grid is in symbolic_grid.csv. Each question below has 540 comparisons paired with the raw condition from the same setting. A boundary meets every weak direction with at least one tie. “Fails” means at least one direction is strictly opposite; other cells can still tie. These are counts over a deliberately constructed Cartesian design, rather than an estimate of real-world prevalence.

| Requested answer | Strict four directions | Boundary | Fails |
|---|---:|---:|---:|
| Any nonzero severity | 50 | 0 | 490 |
| Three-level maximum severity | 23 | 2 | 515 |
| Total severity at least three | 20 | 0 | 520 |
| A's exact receipt plus any severity at least two | 0 | 0 | 540 |

With independent four-level uniform severities, h_A=h_B=.75,.50,.25 for the first three questions. The reliable, equal-price model gives a window 1.25<x<2 for any nonzero severity, 1.5<x<2 for three-level triage, and an empty window for total severity at least three. Increasing concordance while preserving all support and both marginals leaves the single-block certificate probabilities unchanged here. If known structural constraints remove off-diagonal pairs entirely, one exact reading settles the first three questions and their masses become one. An empirical absence is insufficient evidence for a structural zero.

## Calibration and erasures

On the 60 original calibration terrains at one A and one B read per terrain, A-alone furnished a positive OR certificate in 50/60 and B in 45/60. Joint 95% exact marginal bounds are [.6975,.9257] and [.6033,.8644]. In the homogeneous reliable model with calibrated c=1.30867 s and K=41.41133 s held fixed, every h in that box implies the four strict signs for 3.9535%<p<5.9446%. The point-estimated model interval is (3.5558%,5.9446%); the exact uniform-generating-law interval is (3.8001%,5.9446%). The known generating law at the anchor p requires .02568<c/K<.04108; the neutral-calibrated c/K=.03160. Calibration of certificate mass and uncertainty about mean locomotion costs are different quantities.

The following example keeps the same p and tariffs and substitutes each known acceptance probability pair, with OR h set to the 60-layout point estimate. Negative differences favor starting. Missing early readings reveal nothing and can be bought again late. This table is a decision-model stress test, not additional simulator sensing.

| Early A/B acceptance | Colocated raw | Colocated OR | Split raw | Split OR | All strict? |
|---|---:|---:|---:|---:|---|
| 1/1 | +.467 | −.571 | −.778 | +.734 | yes |
| .9/.9 | +.739 | −.362 | −.569 | +.791 | yes |
| .6/.9 | +.929 | −.109 | +.057 | +.964 | no |
| .9/.6 | +.929 | −.266 | −.569 | +.791 | yes |
| .4/.4 | +1.283 | +.609 | +.474 | +1.079 | no |

If an accepted reading itself may be false, a separate gold audit is needed. For an entire terrain whose candidate views are all audited, any wrong asserted answer is contained in the event that a potentially used accepted reading was wrong, conditional on the specified structural support. If a representative future audit finds zero such events in 80 independent terrains in each of three heights, the one-sided familywise 95% upper bound within each height would still be 4.989%. This is an illustrative design calculation, not an observed real-sensor false-report rate. Hard evidence policies should preserve an uncertified cue as a cue. Independent early erasures, exact late verification, and the stated support are essential to the model calculations.

## Continuous empirical motor windows

For each of four cells, each initial action class chooses its lowest mean fixed-rule cost at each demand and price. These are action-class population value estimates with simultaneous uncertainty; the evaluation-set minimizer should not be treated as a separately trained deployable policy. We interpolate the two conditional route bills for each rule, account independently for service failure, recorded scan attempts and completed elevator movements, locate every zero of a paired start-minus-pass difference and find the intersection of the four strict directions. 60 fit and 240 previously held-out layouts are independent. The 6,000-draw held-out stratified paired bootstrap covers 260 contrasts at 16 corners. The common maximum standardized-error quantile was 3.274885. Multilinear interpolation of the resulting bands, followed by monotone min/max projection, yields a conservative interior region of this approximate simultaneous band. See PROTOCOL.md for the full sweep.

With no extra scan or lift charges:

| Failure penalty (s) | Fit four-sign interval (% p) | Test four-sign interval (% p) | Test simultaneous inner interval (% p) |
|---:|---:|---:|---:|
| 0 | 3.482–5.961 | 3.758–5.971 | 4.146–5.705 |
| 30 | 3.482–5.961 | 3.747–5.954 | 4.163–5.663 |
| 120 | 3.482–5.961 | 3.715–5.904 | 4.216–5.521 |
| 300 | 3.482–5.961 | 3.652–5.806 | 4.327–5.230 |

Each of all 36 registered fee settings yielded one strict interval on both splits, with a nonempty inner interval on the test set under the simultaneous procedure. Over the 36 settings, held-out point-window lower edges span 1.888–7.286% and upper edges 3.032–11.274%. The corresponding fit ranges are 1.772–6.796% and 3.070–11.245%. There is no common p shared by all 36 held-out intervals. At F=120 without the other fee, adding c per scan shifts the interval to 7.205–11.154%, and adding K/2 per completed lift leg shifts it to 1.904–3.058%. Those surcharges modify accounting on the recorded robot paths.

Original tariffs, 240 previously held-out terrains, seconds of start minus pass, with no replacement of the R12 primary analysis:

| Request rate | Colocated raw | Colocated OR | Split raw | Split OR |
|---:|---:|---:|---:|---:|
| 0 | +1.234 | +1.234 | +1.363 | +1.363 |
| .025 | +1.197 | +.427 | +.285 | +1.062 |
| .0488444 | +.452 | −.507 | −.743 | +.775 |
| .10 | −1.815 | −2.727 | −2.949 | +.158 |
| .25 | −8.463 | −9.234 | −9.418 | −1.650 |
| .50 | −19.543 | −20.080 | −20.200 | −4.664 |
| .75 | −30.622 | −30.926 | −30.981 | −7.677 |
| 1 | −41.702 | −41.773 | −41.763 | −10.691 |

At .25 and original tariffs all four simultaneous bands favor starting. At the original p, the new wider-domain simultaneous bands are [.249,.611], [−.736,−.279], [−.825,−.609], [.501,1.049] in the same order. At .10 the split OR interval [−.318,.634] includes zero. All open point intervals, replicated costs at p=0 and 1 for every rule, active decision intervals, and anchor bands are in motor_fit.json and motor_test.json. Endpoint prices include the common route and are in seconds-equivalent. All receipts come from the archived R12 event stream.

## Reproduction

From this directory, with Python, NumPy and SciPy, run the following in sequence. The source directory ../matched_station_move supplies fit.json, results.json, policy.py and both cohorts' layout JSON files. No GPU, motor integration, random live service, external solver or re-estimation of a primary parameter is required.

    OPENBLAS_NUM_THREADS=1 python symbolic.py
    OPENBLAS_NUM_THREADS=1 python motor.py
    OPENBLAS_NUM_THREADS=1 python verify.py

The check regenerates the stored four-sign region membership independently at 79,344 rates/settings, verifies the priority impossibility in all 540 instances, and recovers the R12 point estimates to 1.8×10⁻¹⁴ seconds. All machine-generated outputs are deterministic with the recorded numerical library behavior.
