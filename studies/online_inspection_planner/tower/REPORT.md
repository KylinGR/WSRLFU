# Online PO-UCT on the three-storey priority task

The original upstream PO-UCT planner was given a 64-world uniform prior, a one-quarter job probability, the route direction, the priority order, and a public choice between paying for the origin reading and passing. The remaining two landing inspections are mandatory. Once their actual readings and the order arrive, PO-UCT can choose a physical return or an unknown answer if the report is unresolved. If available observations already settle the answer, reporting is the sole remaining action. A scan at the origin removes the optional recovery branch. The number of free decisions is therefore small. The search does not receive the exact action margin, the hidden word or held-out trajectories.

Sixty separately generated calibration layouts supplied 360 native trajectories. Incremental prices are paired means of elapsed time plus 120 seconds for failed physical service. No semantic targets entered this pricing. Going upward, early/pass/return succeeded on 47/50/50 of 60 layouts. The early surcharge 7.606 s includes 1.606 s extra travel/sensing time and 6.000 s extra expected physical failure cost. The return surcharge is 43.476 s. Going downward, every calibration route succeeded; early and return surcharges are 1.966 and 51.876 s. Under the ideal receipt model, pass costs p times the probability of requiring the unseen origin times the cheaper of recovery and unknown. For the first-priority origin this probability is 1. For the last-priority origin it is 1/16. Compare this to the early acquisition surcharge.

| Route and requested report | Exact calibrated plan | Best test loss, seconds | Early versus best pass on test, seconds | Correct PO-UCT root of 24 at 128 / 1,024 / 8,192 |
|---|---|---:|---:|---:|
| Ascending, lowest alert | Inspect | 81.849 | −4.668 | 24 / 24 / 24 |
| Ascending, highest alert | Pass | 77.107 | +4.742 | 24 / 24 / 24 |
| Descending, lowest alert | Pass | 49.612 | +0.044 | 18 / 24 / 24 |
| Descending, highest alert | Inspect | 49.657 | −11.991 | 24 / 24 / 24 |

Both the exact same-calibration model and its prespecified priority rule achieved the same measured mean costs in all four cells as the best policy on the 320 held-out layouts with the allowed receipt-conditional return/unknown actions. At 128 simulations, six searches chose to inspect instead of passing in the descending, lowest-alert cell. These increased cost by .0110 s per shift in that cell averaged over the 24 seeds and .00276 s across all four cells (95% paired solver-seed bootstrap [.00092,.00460]). PO-UCT matched the two comparators at 1,024 and 8,192 simulations for every tested seed. At 1,024 simulations, median root CPU was 4.4–6.0 ms. At 8,192 it was 37.7–46.8 ms. These finite-sample agreements preserve the failure of the parent four-direction statistical gate: the tiny descending/lowest population margin has substantial physical uncertainty. The online comparison is a test of generic recoverability conditional on its model and this held-out population.

Direct re-execution of all 288 policies on 184,320 native layout/order outcomes reproduced each complete expected loss to 5.7e−14 seconds. In a separate 96-mission Go2 check, all missions completed and all 46,744 sampled states and optical events reproduced exactly. The 44 arrival callbacks happened to have no unresolved nonforced returns. We then registered the full first block of 64 worlds, using the two arrangements in which the origin was lowest priority and always issuing the work order. Across these 128 additional closed-loop runs, 112 reached dispatch, seven triggered a second external PO-UCT search and all seven selected the return. All 64,251 trajectory samples matched; 16 physical service failures remained in the outcomes. The two checks partially overlap in environments and are reported separately.

## Reproduction

Install the parent online planning wheels and R12 physical requirements. Run the following five commands in this directory. The raw calibration and the sibling priority experiment's original held-out layouts are included in the joined artifact.

```sh
python compare.py fit
python compare.py score --workers 12
python audit.py
python live.py --workers 12
python live_fullblock.py --workers 12
```

Neutral calibration trajectories can also be generated in a clean calibration folder with the original collect.py and the pinned sibling priority plant. No raw third-party sensor data is needed.
