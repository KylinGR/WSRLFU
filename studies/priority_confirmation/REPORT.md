# Fresh confirmation of priority-dependent inspection value and successful work with an unknown origin

The robot completed a correct, evidence-backed work order while leaving both raw origin fields unobserved in **239/320 ascending** and **298/320 descending** assigned jobs when the origin floor was last in the crew's priority list. With the origin first in that list, the counts were 0/320 and 0/320. The denominator includes failures to reach dispatch and failures after a return. These are outcomes of passing the origin, conditional on issuance. At the fixed one-quarter issuance probability the corresponding joint completed-and-abstained frequencies per assigned shift are 18.67% ascending and 23.28% descending for the last-priority origin.

This fresh cohort used the original three-floor Go2 MuJoCo scene without a controller change, 320 independently seeded layouts and 1,920 complete branch records. Of these, 226 failed physical service (214 walks timed out and 12 trajectories lost stability or left the corridor). Data include both early and pass/return paths in both directions for all 320 layouts. The prior cohort's four absolute first-action predictions failed their simultaneous gate. Its exploratory interaction prompted the following new hypotheses, which were frozen before this second cohort was generated.

## Joint primary tests

Positive seconds indicate that *making the origin the first floor the crew wants to consider*, while keeping the physical route and measured world fixed, increases the relative value of inspecting it early. The signed interaction adds the two route differences because the highest-priority origin is floor 1 ascending and floor 3 descending. The three seconds estimates are correlated, with the third exactly the sum of the first two.

| Preregistered endpoint | Estimated effect | Simultaneous 95% interval |
|---|---:|---:|
| Ascending, change in relative value of an early origin inspection | +9.806 s | +9.092 to +10.520 |
| Descending, change in relative value of an early origin inspection | +12.054 s | +11.908 to +12.200 |
| Route × work-order priority interaction | +21.860 s | +21.123 to +22.597 |
| Ascending, conditional origin-return rate, top minus last | +94.84 percentage points | +92.81 to +96.87 |
| Descending, conditional origin-return rate, top minus last | +94.01 percentage points | +93.30 to +94.72 |
| Ascending, successful service leaving both origin fields unknown, last minus top | +74.69 percentage points | +69.56 to +79.82 |
| Descending, same successful service with unknown origin, last minus top | +93.13 percentage points | +92.07 to +94.18 |

All seven lower bounds exceeded zero in the single prospectively defined family. The simultaneous intervals use 20,000 world-stratified paired multiplier resamples, critical value 2.3811. They quantify uncertainty over the designed simulator terrain population with equal mass on every six-bit world.

| Route / first-priority floor | Assigned jobs | Reached dispatch | Return chosen | Return followed by physical finish | Correct supported finish | Correct supported finish, origin unknown |
|---|---:|---:|---:|---:|---:|---:|
| Ascending / lowest | 320 | 252 | 252 | 251 | 251 | 0 |
| Ascending / highest | 320 | 252 | 13 | 13 | 252 | 239 |
| Descending / lowest | 320 | 317 | 19 | 19 | 317 | 298 |
| Descending / highest | 320 | 317 | 317 | 317 | 317 | 0 |

For instance, the ascending robot lost 68 assignments before dispatch. Changing the priority list on the same 252 reached states changed the number of actual returns selected from 252 to 13. The 239 useful unresolved origin records all culminated in correct physical handovers. All four issued-job pass conditions had zero supported-but-wrong replies.

## Absolute first actions and failure-aware alternatives

The absolute seconds differences below are early minus contingent pass, with one charge of 120 s for failure. Negative favors early. The four point signs again matched the nominal theory, but three simultaneous intervals include zero. Thus this cohort also fails to establish that all four absolute first actions reverse.

| Route/job | Difference | Secondary simultaneous 95% interval |
|---|---:|---:|
| Ascending/lowest | −5.112 | −13.693 to +3.468 |
| Ascending/highest | +4.694 | −4.281 to +13.668 |
| Descending/lowest | +1.976 | −0.069 to +4.021 |
| Descending/highest | −10.078 | −12.053 to −8.103 |

The nominal policy inspects origins with first priority and passes origins with last priority, with a mean mission bill of 63.080 s. The adaptive table learned on the previous 320 layouts uses the known height, direction and work order to account for prior motor failures. It differed from nominal on 365 of the 1,280 route/job cases and averaged 65.028 s. The increased bill was +1.948 s (simultaneous interval +0.128 to +3.769). The table trained without access to the question for the early decision averaged 65.143 s. Its differences against nominal and adaptive were +2.063 s (−0.057 to +4.184) and +0.115 s (−1.027 to +1.258), respectively. The seven secondary intervals share a separate critical value of 2.5122. These comparisons establish a disadvantage of this particular old-trained adaptive table relative to nominal in this cohort; they do not establish superiority over every route-aware baseline or a full belief policy.

## Reproduction

The local protocol lock records UTC time, controller/source and physical asset hashes, old-trained decision table, analysis code and fresh seed namespace. No development seeds or old motor paths enter the 320 confirmation layouts.

    OPENBLAS_NUM_THREADS=1 python run.py validate
    OPENBLAS_NUM_THREADS=1 python score.py evaluate
    OPENBLAS_NUM_THREADS=1 python audit.py

The independent decode verified 19,248 accepted per-frame optical channels against the six latent gauge bits, with zero wrong channel readings, and found all 640 paired motor prefixes identical through the reached or failed dispatch event. Independent bills and primary estimates agreed with the registered score within 1.1×10⁻¹³. The audit records a SHA-256 for all 640 native layout/event and trace files. To regenerate missing native layouts and traces use the same environment and collector with `python run.py collect --workers 46`. Paths already present are reused; use a clean copy with the same lock and without test_raw to regenerate every path. The old-data decision table and its original training-data checksum are in study_decisions.json.
