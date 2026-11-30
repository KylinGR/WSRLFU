# When does knowing the reporting requirement change the first action?

This secondary sensitivity analysis was conducted after the R17 paper and the live 36-layout outcomes were frozen. All model decisions are fitted on the original 18 calibration layouts. The evaluation reuses the fresh 36-layout sample of that paper. It adds no new physical branches or independent layouts.

Let the dispatch be a forecast or a signed receipt, with signed jobs occurring with probability q. For an initial action a, let C(a,k) be the expected loss under dispatch k when its subsequent actions and declaration may still depend on the dispatch. The price of delaying the instruction until after the first movement is the minimum over common first actions of the mixture of the two costs, minus the mixture of the two dispatch-specific minima. The optimum is the lower envelope of four affine functions of q, one for each shared root action. A common-first planner is allowed to make every subsequent decision using the true order. This is the ordinary value of revealing the instruction early.

Changing the cargo prior also changes what a forecast can justify. We computed all breakpoints over drum prior 0.5 to 1, from the 18-layout calibration records. For each terminal reading, the costs of declaring carton, declaring drum or abstaining are affine functions of the cargo prior under each of the two contracts. Between their intersections the optimal terminal choices are fixed. We enumerated all 12 feasible closed-loop motor policies and took the lower envelope of their costs on each interval. Endpoints below are policy ties. Report and loss prices are the original 0, 90 and 180 equivalent seconds.

| Cargo prior in the fitted model | Forecast motor policy | Signed motor policy |
|---|---|---|
| 0.500–0.746 | Buy the side view, descend if blocked and wait if open | Buy the side view, descend if blocked and wait if open |
| 0.746–0.777 | Buy the side view, finish with a forecast if blocked and wait if open | Buy the side view, descend if blocked and wait if open |
| 0.777–1.000 | Finish directly with a forecast | Buy the side view, descend if blocked and wait if open |

This distinguishes two separate effects of changing the requested semantic commitment. For intermediate priors the two jobs buy the same image and choose different subsequent motions when it reveals a blocked wing. At higher priors the jobs disagree about buying that image at all. With these prices a signed report about almost certain cargo still requires a source. The numerical transition points depend on this apparatus and the fitted travel times; they are not population estimates.

At the original 7/8 prior, a shared-first planner fitted on the 18 layouts finishes directly when fewer than 9.743% of the assignments require signed service. With more signed jobs, it buys the preview. Supplying the true work order before movement saves 2.493 equivalent seconds per job on the 36 layouts at an even job mix, reproducing the frozen comparison. The sensitivity calculations keep both held-out jobs and weights explicit. At a balanced cargo prior both work orders choose the same root even when their proportions change.

Run `python analyze.py` to refit and evaluate the two-order controls, then `python frontier.py` to reproduce the exact breakpoints of the calibration model. Both read existing frozen source tables without changing them.

An additional complete sensitivity grid (post hoc) crossed four cargo priors, six omission prices from 15 to 180, and five wrong-to-omission ratios from 1 to 8. The full table in `price_grid.json` retains all 120 fits and independent-36 scores. The two contracts chose different first motions in 37 of 120 settings. At 7/8 drum probability and ratio 2 both finished immediately at omission prices 15 and 30. At prices 60, 90 and 120, a forecast finished and a signed job purchased a side view. At 180, both bought the view. Even at the same error-to-omission ratio, the absolute price relative to movement can change which kind of knowledge to acquire. Run `python prices.py` for all comparisons.
