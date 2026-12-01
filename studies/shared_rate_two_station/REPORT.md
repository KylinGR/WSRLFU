# When both observations use the same uncertain receiver

A mobile robot can request an early return/through reading, take a later one on its route, endorse a sign it has observed, or leave the report open. Which facts can it resolve if the same uncertain link serves both requests? We used the recorded early sign, late sign, elapsed time and multipoint laser reference from 102 calibration and 479 evaluation station pairs. The evaluation set covers 12 OpenLORIS visits and includes three with no eligible pair, out of 1,050 scheduled target/visit queries. Packet erasures are an imposed observation model. The original robot’s physical path stays fixed.

## One interior rate changes the optimal strategy in the low-cost condition

At the registered low price of .05 per acquisition and zero delay charge, fitting a policy using only erasure probabilities 0 and .5 gave a nominal worst regret of .005173. The same executable policy incurred **.006030** at an interior rate **p=.380556**. Allowing the adversary this rate changed the optimal first action. The robot increased its probability of inspecting early from .6596 to .6931. If it acquired early and received no sign or an erased packet, it then requested the late station. Otherwise it had an admissible current sign to report. The corrected policy’s fitted worst regret was **.005436**, with a matching lower bound from an adversary placing .6931 mass at zero and .3069 at the interior rate. This is a simulation of packet loss on real-recorded signs. The loss unit is the cost of an unsigned report.

In the primary .25-per-acquisition condition without delay charge, the endpoint method already found the continuous optimum: wait for the late station with probability .5429 and otherwise abstain. It does not require two observations, and its fitted worst regret was .042577. Endpoints also sufficed for the other four registered fee/delay combinations. Pairwise dominance can still reverse within a condition where endpoints give the correct minimax answer. In the primary fitted data a pair of feasible deterministic rules tied at both endpoints but differed by .03125 at .25; the fitted difference polynomial is .25p−.50p². Neither rule in this diagnostic is claimed to be minimax.

| Per acquisition | Per second of delay | Continuous fit | Endpoint policy, actual continuous fit regret | One-station continuous fit | Continuous test | Endpoint test | Midpoint test |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .05 | 0 | .005436 | .006030 | .017714 | .013333 | .014790 | 0 |
| .05 | .01 | 0 | 0 | .028138 | .004086 | .004086 | .004086 |
| .25 | 0 | .042577 | .042577 | .042577 | .077542 | .077542 | .040188 |
| .25 | .01 | .030732 | .030732 | .030732 | .068542 | .068542 | .089454 |
| .50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| .50 | .01 | 0 | 0 | 0 | 0 | 0 | 0 |

The three test columns use frozen training controls and the exact maximum over the whole interval against a rate-aware oracle recomputed on the test cohort. At .05 with no delay charge, the peak for the continuous-trained policy transferred to p=.399194. At this price a deterministic rule that always requests the early reading and acquires the late reading only if the first is erased or indeterminate achieved the test-hindsight optimum throughout [0,.5]. The training midpoint policy had the same behavior. The continuous certificate repaired the endpoint approximation on the fit and reduced its transferred regret, while this simpler rule achieved lower held-out loss. The separate finite panel at 0,.1,.25,.4,.5 compares frozen policies to rate-aware controls fitted on training. For example, at .05 with delay charge .01 the continuous strategy had zero excess on that panel but .004086 excess against the continuous test-hindsight oracle. Endpoint method errors and transfer between recorded visits are distinct effects.

Beyond the fitted rate interval the ranking can change again. Over [.5,1] on the low-cost no-delay test model, the exact maximal excess versus hindsight was .084656 for the continuous-trained policy, .082979 for the endpoint-trained policy and .100000 for the midpoint rule. This test has no in-range guarantee. All six fee combinations, the out-of-range panel .6,.75,1, signed and open decisions, second reads, passage delay, and absolute losses are in results.json.

## Continuous certificate and independent numerical check

If each of two packet receptions is independently erased conditional on the same rate p, a fixed history-dependent controller’s cost is quadratic. Conditional costs from the four erasure masks enter with weights (1−p)², p(1−p), p(1−p), p². For a fixed deployable strategy, its regret is the maximum over all informed deterministic rivals of their quadratic cost differences. The maximum of each difference on a closed interval occurs at one of the two endpoints or at its internal stationary maximum. Maximizing over all such pairs yields an exact separator up to floating-point error. A sequence-form linear program solves the mixed controller on a finite set of adversary rates. Adding the separating rate repeats until the restricted-game lower and certified continuous upper bounds agree. The six fitted full-game primal/dual gaps were below 1e-14. All pure policies were compared up to realization equivalence, omitting arbitrary choices after an action that the policy itself never takes.

The complete tree contains 16,905 such deterministic plans, including nine that can inspect at most one station. At .05 and zero delay charge 3,632 pure policies had a true continuous regret above their endpoint evaluation. Their largest understatement was .021452, from .150490 at the endpoints to .171943 at p=.274419. At .25 and zero delay charge none of the 16,905 pure policies’ regret relative to the entire informed lower envelope was underestimated by endpoints. Yet the selected pairwise comparison reversed as above. This distinction matters when certifying a particular claim of dominance.

The fit, frozen controls, schedule, and saved hash precede this study’s evaluation on the twelve recorded visits. These source data had already appeared in earlier investigations. The repeated-rate study used no new physical trajectories. A second program implemented the 16,905 contingent plans and the per-mask quadratic independently. It rechecked 573 stored polynomials, worst values, finite normal-form game bounds and pure-policy witnesses to a maximum error of 1.91e-14. Direct ticket-level integration agreed with the primary coefficient calculation within 1.60e-14. Attribution and source acquisition for the registered readings are in the sibling registered_ray_patrol and two_station_disclosure studies.

Run from this directory with the parent two_station_disclosure code, registered_ray_patrol/measurements.json, NumPy and SciPy available.

```sh
sha256sum -c protocol.sha256
sha256sum -c implementation.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run.py fit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run.py test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 verify.py
```
