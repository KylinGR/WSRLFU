# What could a slightly informative front image buy?

In the original matched quadruped simulation, the robot spent 46.350 seconds taking a side view and using it to choose where to collect a cargo photograph. With the side image masked, the trained policy descended directly in 54.178 seconds. Both signed every job. We reused all 18 calibration and 60 held-out layouts, comprising 1,872 measured paths across both folds, and varied an artificial signal about the gate. This is a secondary analysis of previously observed routes. Every signal is free, arrives before route choice, and carries zero cargo information at fixed gate and layout. The six-path masked planner still has the physical option to move laterally. It cannot see the resulting gate image before committing to a continuation.

## The most favorable signal for the masked planner

At TV δ, a channel that reveals the correct gate with probability δ and otherwise flags an erasure attains the best possible binary-state information bound. In each matched nuisance/cargo pair a generous comparator knows all twelve potential costs and the cargo, and can use a valid exposure wherever one exists. At equal gate probability its common-route minimum averages 54.0643 seconds, and its gate-specific minimum averages 46.2902. Thus its sharp worst-case front-cost floor for a common pairwise TV cap ε is **54.0643 − 7.7742 ε**. To reach the measured 46.350-second paid-side policy, even this oracle needs **ε ≥ 0.99230**. A front cue targeted exclusively to nuisance/cargo pairs with the largest value of revelation still requires **mean conditional TV ≥ 0.99195**. These are empirical bounds for the six-route table. The corresponding table for three direct routes has b=o=54.1780: even perfect gate information saves no time there, because a cargo photograph upstairs requires the lateral viewpoint.

## Same total variation, different routing decisions

The signed policy was selected from the 18 calibration layouts at each signal model and prior, then priced on all 60 assessment layouts. Signal probabilities were integrated exactly. The table gives mean excess priced seconds of the six-path masked policy over the original paid-side policy. An unfilled signature costs 90 equivalent seconds. The original and flagged-channel policies complete every signature, so their priced costs coincide with elapsed time.

| Front TV δ | Flagged reveal | Symmetric noisy gate bit | Symmetric bit, require every signature |
|---:|---:|---:|---:|
| 0 | 7.828 | 7.828 | 7.828 |
| .10 | 7.045 | 7.828 | 7.828 |
| .50 | 3.913 | 7.828 | 7.828 |
| .75 | 1.955 | 5.622 | 7.828 |
| .90 | .780 | 2.247 | 7.828 |
| .99 | .075 | .222 | 7.828 |
| .999 | .005 | .020 | 7.828 |
| 1 | −.003 | −.003 | −.003 |

* **Flagged assistance.** On a reliable open signal the trained policy moves laterally and waits. It descends after a closed signal or erasure. Its assessment cost is 54.178−7.831δ. It reaches the original 46.350 benchmark at δ≈0.99962 while signing every job. Give the original sighted planner the same free cue, and the two reach equal loss at δ=1.
* **A noisy bit.** A signal correct with probability (1+δ)/2 has exactly the same TV. The equal-prior trained masked planner ignores it up to about δ=.651. At δ=.75 it uses 46.347 seconds of motion but 6.25% of expected signatures go unfilled, yielding 51.972 priced seconds. The first crossover against the original 46.350 benchmark is δ≈.99987 in priced loss, with about 0.00333% of signatures still unfilled. Requiring complete service gives a different result: either signal remains compatible with both gates for every δ<1. The masked policy then descends throughout and costs 54.178 seconds. At δ=1 it can condition its lateral waiting on a certain open gate and retain every signature.
* **Both planners get the noisy bit.** The plans were learned independently on 18 layouts. At δ=.99 the side-enabled planner incurs 46.386 on the 60 layouts, slightly above the original 46.350 despite richer information. This finite-sample policy switch does not violate monotonicity of optimal Bayes value within a single population. The masked price is 46.572 at the same δ; its excess over the equally informed side-enabled planner is .186.
* **Finite precision.** The held-out six-path policy that knows the gate beats the original signed policy by just .003 seconds. A 20,000-draw exploratory paired bootstrap preserving height strata puts the signed difference (fully informed masked minus original side) at [−.040, +.033] seconds. The flagged linear intersection, algebraically extended beyond 1, ranges from .99488 to 1.00422 in the central 95% of these draws; 8,831 draws put it above 1. The analogous finite-table oracle threshold interval is [.98920,.99512]. These describe sensitivity to layouts conditional on the calibration policies, not precision on a real optical leakage parameter.

## Operator objective and asymmetric gates

Here π is the prior that the gate is open, varied independently of cargo. The second column gives the original side purchase's advantage against optimal masked routing in each reweighted task. The crossovers use the original side-enabled policy for that prior trained without the extra signal.

| π(open) | Original signed advantage (priced s) | Flagged threshold | Symmetric threshold, priced |
|---:|---:|---:|---:|
| .10 | 1.561 | .99655 | .99984 |
| .25 | 3.911 | .99885 | .99985 |
| .50 | 7.828 | .99962 | .99987 |
| .75 | 11.745 | .99987 | .99990 |
| .90 | 7.433 | .99992 | .99994 |

With a 7/8 prior for cargo class one, a permissive forecast can report that class without a receipt. The 18-layout trained forecast policy costs 25.979 priced seconds across every tested gate prior and leakage level; it does not buy a verification image. Requiring an actual cargo signature under the same 7/8 cargo prior restores the signed values above. Foreknowledge about a gate concerns the availability of a future source; whether that source is worth obtaining depends on the work order.

## Reproduction

Run the following from this directory with Python 3 and NumPy. The only numerical inputs are the previously published 18-layout fit and 60-layout assessment tables in the sibling rgb_alias_option directory. The independent check integrates each channel over every layout/world and confirms 72 priced policy values. It also checks the two descent routes' cross-gate time identities, reports separate durations and successful-signature fractions, and resamples all four matched worlds together. No native trajectory is regenerated.

```sh
python3 analyze.py
python3 audit.py
```

The optional figure can be generated with python3 plot.py (Matplotlib). It is supplied as leakage.pdf and leakage.png.

DESIGN.md specifies the analysis before the new calculations, with the original results already known. THEORY.md gives the bound, its equality conditions, and what a physical camera study could identify. results.json records each prior, signal, menu and cutoff. audit.json includes the duration/service decomposition as well as the 95% sensitivity intervals. The fixed original raw-frame equality audit is ../rgb_alias_patrol/audit.json; its deterministic test conditions should accompany any interpretation beyond these 60 layouts.
