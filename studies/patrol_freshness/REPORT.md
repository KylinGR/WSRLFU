# Time-valid evidence on a two-floor Go2 patrol

On 128 new simulated patrol layouts, the Go2 had to report both the initial and the current value of a maintenance question. Reusing the first answer for both times produced a wrong current answer on 120 of 512 layout–question pairs. Replacing the first answer with the last produced a wrong *historical* answer on the same 120 pairs. Retaining the historical receipt and refreshing only an unresolved current report answered both questions correctly on all 512 pairs. Relative to a controller that tracks each affected channel and revisits if any input of the query is invalidated, it saved **5.43 seconds per assigned mission** (simultaneous 95% interval **4.33 to 6.53**). The joint preregistered family passed. [Protocol](PROTOCOL.md) · [Numerical results](results.json)

In layout 0 the robot saw A=0, B=1 at 1.10 s. At 23.12 s its upstairs optical inspection found that A had been serviced and B had not. For “is either indicator on?”, the retained B observation certified yes at both times. The upstairs mission finished at 24.54 s. For “is A on?”, both A=0 and A=1 remained possible upstairs. A paid return to the lower gauge gave A=1, and the robot finished back upstairs at 68.12 s. Its timestamped answer was therefore “initially no, now yes.” The upper signal said which channel had been touched; some maintenance operations restored the very same value. [Optical and route audit](audit.json)

## Matched policies

The following rows replay the two newly integrated alternatives for each of the four registered questions in each layout. “Both correct” includes physical arrival and two resolved correct answers. Time includes every inspection, gate and elevator movement. The historical and latest observations are both preserved by the refresh controllers.

| Policy | Return to lower floor | Both correct | Error in earlier report | Error in current report | Mean time (s) |
|---|---:|---:|---:|---:|---:|
| Keep the first answer | 0% | 76.56% | 0% | 23.44% | 24.35 |
| Overwrite both times with the latest answer | 100% | 76.56% | 23.44% | 0% | 67.88 |
| Always refresh | 100% | 100% | 0% | 0% | 67.88 |
| Refresh on any maintenance flag | 75% | 100% | 0% | 0% | 57.00 |
| Refresh on any invalidated query input | 62.5% | 100% | 0% | 0% | 51.56 |
| Refresh if the query is unresolved | 50% | 100% | 0% | 0% | 46.13 |
| Enumerate all compatible current states | 50% | 100% | 0% | 0% | 46.13 |
| Explicitly defer unresolved reports and continue | 0% | 50% | 0% | 0% | 24.35 |

The improvement in jointly correct service over keeping the first answer was **23.44 percentage points**, with simultaneous 95% interval **17.97 to 29.30**. Half of the keep-old controller's definitive current claims lacked a supporting unique answer at dispatch, including lucky guesses. The explicit-deferral controller left 256 current questions unanswered. Every physical mission reached its destination and no bought channel was unread in this test. Comparators therefore faced the value-of-information and travel trade-off without rescue from a motor failure. Under the registered 120-second penalty for a mission with a wrong or absent answer, mean cost was 46.13 s for selective, 52.48 s for keep-old and 84.35 s for deferral.

For the raw A or B question, selective tied the per-channel change controller exactly. For OR it saved 10.84 s, and for AND it saved 10.88 s. The exact compatible-world enumerator selected the same action in every case. This experiment isolates which time-indexed evidence is sufficient; it establishes no advantage over an exact planner with the same representation.

## Closed-loop and counterfactual checks

There were **512 genuinely new native Go2 missions** on the main 128 layouts. Each layout supplied independently integrated stop and return probes, plus two independently integrated missions in which selective and dependency-based controllers received one assigned query, acquired their own sensor readings and chose their return at dispatch. On these **256 closed-loop missions**, both controllers delivered all 128 assigned reports correctly. Selective returned 64 times and averaged 46.14 s. The dependency controller returned 77 times and averaged 50.55 s. Independent inspection of stored traces verified exact agreement of each online route, its optical shots and motor trajectory with its corresponding branch probe. The four-question policy table uses branch replay and is distinct from this active-query set.

Across the 512 main integrations the independent audit reconstructed 5,172 optical rays, 2,586 two-frame channel receipts and 1,050 physical elevator rides. All 39,688 interior ride samples had foot contact. The minimum average contact load per ride was 133.79 N, and the largest closed-gate displacement was 0.00193 m. The independent analysis regenerated 4,096 policy–question outcomes without importing the policy functions. [Audit](audit.json) · [Raw file hashes](physical_hashes.json)

A supplementary matched intervention held the original truth, upstairs flag, terrain and query fixed and reversed only the serviced channels' hidden destination values. Across 16 paired layouts and 32 additional fresh Go2 integrations, all dispatch histories, return choices and sampled robot/platform poses were identical to their original counterparts. Of 54 available paired downstairs channel reads, 35 changed exactly as commanded and 19 stayed the same. The results demonstrate that the upstairs sensor could resolve a maintenance event without disclosing its outcome. [Supplement specification](COUNTERFACTUAL_AUDIT.md) · [Outcome](counterfactual.json)

This is a simulated facility with a persistent, complete per-channel annunciator, one intervention interval, and a fixed pair of checkpoints. The schedule fully crosses 64 old-state, maintenance-mask and command combinations twice. Its fractions summarize this balanced design. An upstairs light that can silently miss a downstairs operation breaks the certificate for the retained value. Physical quadruped operation in a building, arbitrary changes after dispatch and field rates of maintenance remain unmeasured.
