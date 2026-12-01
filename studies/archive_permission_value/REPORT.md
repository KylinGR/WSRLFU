# When can the robot give up access to a dated fact?

In a two-floor simulated Go2 patrol, yesterday’s shutter record can help the robot decide where to photograph today’s delivery. We remove access to selected archive entries at specified points in the route. Every policy retains access to the same cameras, physical motions, reports and remaining records. The reference in every comparison can read either history at the posted fee and delay and is informed of the two mismatch rates. Fixing this reference measures what the robot loses by renouncing a particular permission.

With the primary service (instantaneous early lookup, 12 s after the side view, fee 8 per record), an agent given the nominal mismatch rates (.15, .15) can give up all access to the **upper camera’s history** at zero increase in optimal expected loss. With and without this permission it reads the lower history, signs a correct name on 55% of held-out jobs, and incurs mean held-out loss 87.35542. Giving up the lower history instead raises nominal loss by 3.57917 on the fit and 3.68708 on the test layouts. Both restricted nominal controllers lacking lower history choose zero historical reads.

When the two rates can independently lie anywhere in [0,.5], the upper history has a small, positive option value even though requesting it was unnecessary on the nominal model. Removing it increases fitted minimax regret by **0.21993** over 6.76505. The corresponding seven-shift test excess increases by **0.22747** over 6.90903. In one unrestricted robust optimum the robot opens the upper archive as its first action on 8.51% of dispatches. Losing the lower history has a larger cost, **4.35890 fitted and 4.39631 held out**. Under a different service (4 s before, no radio after the side view, fee 8), removing the upper history has zero marginal effect even for separately unknown mismatch rates. A zero penalty certifies that some optimum can forgo the permission under the specified observation model, rates, cost, and timing.

## Comparing early and late access

With both records available only **after** the lateral view, the robot can attain the unrestricted minimax value when lookups take no time throughout. Giving it only **before**-view access instead increases regret by 2.00497. Once late lookup takes 12 s, the ordering reverses. In that service, giving the robot only before-view access preserves the unrestricted value; requiring both records to wait until after the view increases it by **4.47775**. On the paired evaluation layouts the two respective before-only penalties were 1.96689 and 0, and the after-only penalties were 0 and 4.52914. These results concern access rights. They do not require the robot to read both available records.

Each cell below gives the increase in fitted worst-case regret / increase in maximum held-out excess, in seconds-equivalent, relative to the unrestricted mixed feedback policy. Training uses the whole continuous rectangle. The held-out column compares maxima over the seven originally registered shifts, not the largest paired difference at a single shift. Baseline absolute fit/test values by column are 3.42433/3.42737, 6.76505/6.90903, 6.38777/6.40402 and 5.45397/5.62621. Zeros are within 1e-7. The extra fee is charged separately from physical wait time.

| Archive permission | 0/12 s, fee 0 | 0/12 s, fee 8 | 0/0 s, fee 8 | 4/offline, fee 8 |
|---|---:|---:|---:|---:|
| Full | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Lower only | 8.165 / 8.269 | 0.220 / 0.227 | 1.104 / 1.099 | 0 / 0 |
| Upper only | 15.725 / 15.780 | 4.359 / 4.396 | 6.476 / 6.573 | 3.834 / 3.955 |
| Neither | 21.822 / 21.986 | 4.522 / 4.575 | 7.633 / 7.673 | 3.834 / 3.955 |
| Both only after the side view | 19.043 / 19.198 | 4.478 / 4.529 | 0 / 0 | 3.834 / 3.955 |
| Both only before the side view | 0 / 0 | 0 / 0 | 2.005 / 1.967 | 0 / 0 |
| Upper only after, lower as usual | 5.304 / 5.391 | 0.176 / 0.182 | 0 / 0 | 0 / 0 |
| Lower only after, upper as usual | 15.725 / 15.780 | 4.359 / 4.396 | 0 / 0 | 3.834 / 3.955 |

## Model, uncertainty, and reproduction

The existing 576 native Go2 simulation branches from six layouts supplied the fitting model. All 32 restricted-policy solutions and full-access reference plans were frozen before this analysis scored them on the 1,152 previously recorded branches from twelve other layouts. The latter data had already been used for prior studies of the unrestricted planner. Each path has at most one current exposure. Fixed-policy cost is affine in both hidden rates, making its regret against the full-access informed optimum convex. A linear program over realizations therefore needs the four corner constraints to certify the entire fitted rectangle. Each solution was checked against an independently coded backward induction at its dual worst-case distribution. The larger population of deployment buildings is outside these fixed-model guarantees. These policy permission interventions change a planning/evaluation model on stored native simulator outcomes. They do not demonstrate a hardware intervention or a gain in storage cost.

Run with Python, NumPy and SciPy in this directory, with the sibling priced patrol branch bank, sequence-policy solver and previously published two-rate results in place.

```sh
sha256sum -c protocol.sha256
sha256sum -c implementation.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run.py fit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run.py test
OPENBLAS_NUM_THREADS=1 python3 verify.py
```

The frozen action-path vectors are in frozen_policies.json; fit.json also contains their digest, all common reference costs, upper/lower bounds and adversary weights. results.json stores seven-shift metrics, all twelve layout-level excess vectors and the nominal study. An independent literal check verified all 651 positive deployed action realizations obey the stipulated access rights. The full-access test references reproduced the earlier solver at all 28 test condition/shift pairs, and the maximum discrepancy across checks was below 3e-14.
