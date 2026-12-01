# Which conclusions survive changes in prices and camera mistakes?

A simulated quadruped can consult two historical shutter records before and after its lateral motion. Its later camera can sign the cargo class or withhold a report. The price grid crosses two service schedules, two returned-class flip probabilities, three archive fees, three omission prices and three wrong-signature prices. All 108 variants use the six existing training layouts and twelve test layouts. Fee and service are disclosed in each game. Both camera mismatch rates stay hidden on the rectangle [0, 0.5]². The informed comparator knows those two rates, pays the same prices and has full access. The current-camera flip is independent of the physical cargo, past record, serving shutter and eligibility. A silent camera stays silent.

## The timing reversal has a limited price range

For each of 54 combinations of flip probability and prices, compare early-only and late-only historical access under both 0/0 s and 0/12 s retrieval. A strict reversal requires that late-only strictly beat early-only in the instant service and early-only strictly beat late-only under a delayed post-view lookup. It occurred in **19/54** settings. Both schedules tied in 21, and at least one preference ran opposite in 14. Zero cases had exactly one strict preference in the hypothesized direction and one tie. All 54 classifications matched between fitting and evaluation. These counts describe the registered factorial grid of costs.

| Group of paired schedules | Pairs | Strict reversal | Both services tied | Opposite on ≥1 service |
|---|---:|---:|---:|---:|
| Archive fee 0 | 18 | 0 | 4 | 14 |
| Archive fee 8 | 18 | 10 | 8 | 0 |
| Archive fee 16 | 18 | 9 | 9 | 0 |
| Clean returns | 27 | 12 | 6 | 9 |
| 15% returned-class flips | 27 | 7 | 15 | 5 |

At the original prices (fee 8, omission 90, wrong 180) with clean returns, late-only and early-only had held-out maximum excess 6.404 versus 8.371 under 0/0 s, and 11.438 versus 6.909 under 0/12 s. At these very same prices with a 15% chance of a flipped class, the full optimal controller passed at dispatch in either service. All 24 held-out layout/wing combinations on that route had no terminal evidence source. Its mean loss was 93.357, including an omission charge of 90. All four evaluated permissions/controllers had zero fitted and held-out excess against the equally priced informed planner. Zero regret can coincide with withholding every answer.

## A private policy draw and a complete deterministic feedback plan

The unrestricted randomized policy achieved strictly smaller fitted worst-case excess than the globally optimized deterministic feedback policy in **66/108** conditions and tied in 42. Applying the frozen policies to the seven registered held-out rate pairs yielded 66 smaller maxima, 42 ties and zero larger maxima. The fitted gains ranged from zero (within tolerance) to 5.818, and the held-out gains ranged from zero to 5.728. The deterministic comparator could respond to every available public observation and previous read. The additional uncertainty in these 108 games is a source model, with all tariffs known at dispatch.

| Group | Held-out comparisons | Strictly lower maximum with private draw | Tie | Greater | Largest decrease |
|---|---:|---:|---:|---:|---:|
| Clean returns | 54 | 42 | 12 | 0 | 3.787 |
| 15% returned-class flips | 54 | 24 | 30 | 0 | 5.728 |
| Fee 0 | 36 | 28 | 8 | 0 | 1.828 |
| Fee 8 | 36 | 20 | 16 | 0 | 5.728 |
| Fee 16 | 36 | 18 | 18 | 0 | 3.555 |
| Omission price 45 | 36 | 6 | 30 | 0 | 0.097 |
| Omission price 90 | 36 | 24 | 12 | 0 | 3.388 |
| Omission price 180 | 36 | 36 | 0 | 0 | 5.728 |

In the clean primary condition, delayed retrieval gave held-out maxima of 10.297 for the best fitted pure plan and 6.909 for the fitted mixed strategy. The difference of 3.388 recovers the independent earlier solver. The per-game table and all noise, price, omission and wrong-signature strata are in verification.json. Each held-out maximum is over seven differences relative to a fitted rate-informed policy executed on the same test layouts. It is not a bound on an unobserved deployment population.

## Independent computation

The audit reuses the previous public action alphabet and perfect-recall flow constraints. It builds new terminal coefficients without importing the sweep implementation. Entire trajectories carry their route time, counted archive calls and a default unsigned report. The separate signed-leaf terms sum over the two physical hidden shutters, cargo and the final class-flip outcomes. It resolves 324 continuous sequence-form problems and 108 mixed-integer problems. Bayesian backward induction certifies mixed dual bounds. Every optimal rounded deterministic realization satisfies all flow equalities exactly and agrees with the integer solver's bound. The largest computed discrepancy across fitted values, attainable lower bounds and the stored solutions was 3.73×10⁻¹⁰. Recomputing all 3,024 held-out shift-specific excesses differed by at most 3.42×10⁻¹³. Numeric tie tolerance was 10⁻⁷.

Run the following in the study directory with the v7 native Go2 archive and the sequence-policy and archive-permission modules installed in their usual sibling directories.

```sh
OPENBLAS_NUM_THREADS=1 python3 sweep.py fit
OPENBLAS_NUM_THREADS=1 python3 sweep.py test
OPENBLAS_NUM_THREADS=1 python3 verify.py
```
