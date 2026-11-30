# Belief-space and value-of-information search on the same sensor interface

The exact complete-model planner on 480 existing independent layouts (1,920 crossed worlds) obtains 70.655 equivalent seconds on signed work orders. It signs 1,576, leaves 336 open and has eight mandatory failures. Calibrating on 36 layouts and averaging over eight independent search seeds gave the following mean costs. Every control searches over the same available physical actions and sees only purchased observations on each test run.

| Simulations per planning node | Belief UCT with exact risk | VOIMCP with explicit report actions | VOIMCP with exact terminal risk |
|---:|---:|---:|---:|
| 32 | 77.85 | 88.55 | 81.75 |
| 128 | 72.41 | 83.79 | 80.42 |
| 512 | 72.41 | 83.09 | 72.41 |
| 4,096 | 70.65 | 72.41 | 72.41 |

At 4,096 simulations the mean wall-clock milliseconds per cached real-history decision were 68.15 / 84.49 / 64.53 respectively, measured while multiple fits ran concurrently on one host. This small finite model admits a cheaper exact dynamic program. The Monte Carlo results concern the complete-model planning baseline. None gives the online robot permission to read future test labels. The signed costs include omission and error prices; they are distinct from actual wall time and from quadruped travel seconds. At 32, 128, 512 and 4096 simulations all eight individual costs, query counts, simulated transitions, node counts, elapsed robot time and root action counts are in `results.json`. `tuning.json` retains the complete threefold calibration grid. The reader can check instrument effects and each contract independently.

We implemented exact-belief UCT from the belief-MDP formulation of Thomas, Hutin and Buffet. We implemented the observation-processing search from Laouar, Ho and Sunberg, retaining open/closed exploration with explicit reports and a second, analytically collapsed terminal variant. The authors' pinned public VOIMCP repository supplied their supplementary document. It did not supply an executable solver at that revision. Plain POUCT results in the earlier patrol use the official pomdp_py engine. The exact-belief solver here differs from the particle-based rho-POMCP solver proposed in the same 2020 paper. [Monte Carlo Information-Oriented Planning](https://doi.org/10.3233/FAIA200368), [VOIMCP](https://arxiv.org/abs/2604.01434), [authors' supplement](https://github.com/CU-ADCL/ICAPS2026-VOIMCP/tree/b367b889abc302f2a6234481de7d2958de30d109).

In a checkout with the numerical tables for the wider-camera patrol, run `OPENBLAS_NUM_THREADS=1 python experiment.py test --workers 4`. The settings and their hashes are checked before evaluation. Clock times will vary. To rerun tuning from scratch, use a separate temporary copy without the supplied `lock.json`, then run `python experiment.py tune` followed by the test command. Source tables are the actual fitted and prespecified confirmation recordings. No new independent layouts were generated for this solver comparison.
