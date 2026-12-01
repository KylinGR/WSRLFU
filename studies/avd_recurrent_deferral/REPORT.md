# What happens when a mobile searcher delays one uncertain location report?

The robot can decline its first proposed target box, move to a new camera view and continue its original recurrent search policy. On the two-home familiar-target benchmark, a detector gate selected on training homes produced five additional correct jobs and 20 fewer incorrect reports. Every added success passed through the same erroneous candidate view. When transferred unchanged to five unfamiliar goals in three rearranged homes, the gate produced 152 fewer wrong-instance reports and **11 fewer successful searches**. An uncertain current box can still be the robot’s best remaining opportunity to finish.

## A single physical intervention

We restored the Schmid et al. Faster R-CNN DRQN and retained its actor, candidate boxes, graph, six recurrent tensors, unrestricted original motion policy and 125-action limit. At the first proposed box, a gate may replace SIGN with the highest-Q legal movement to a different frame. The source policy then controls every remaining action. Its next signature terminates the episode. Every movement and resulting proposal follows the recorded author camera graph. A proposed box at the deadline or a view with no distinct successor is accepted. The benchmark offers physical image acquisitions on a prerecorded graph and has no measured robot travel time or new on-robot deployment. [Original code and author archive](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)

Before adjudicating alternative held-out outcomes, we replayed 75 native training assignments and 520 deterministic additional starts from 12 training homes. Of 595 separate starts, 489 proposed a box and 479 of those were correct. A leave-one-physical-house-out prediction of current correctness used the detector score, Q advantage of signing and recent distinct-view evidence. It selected no intervention, as did a separately registered predictor of the value of continued search. A simpler comparator using the source detector alone selected 0.10 from the same fixed cutoff grid. On training, it changed 26 decisions, moving correct/wrong/open from 479/10/106 to 480/8/107. All retained test results use these frozen fits. [Registered design](PROTOCOL.md) · [Paired value protocol](VALUE.md) · [Fitted parameters and complete grids](expected/fit.json)

## Familiar targets in two physically held-out homes

| Policy | Correct | Wrong | Deadline open | First-sign deferrals | Correct gained / lost | Actions |
|---|---:|---:|---:|---:|---:|---:|
| Published termination | 352 | 35 | 213 | 0 | 0 / 0 | 39,122 |
| Training-selected multifeature reliability | 352 | 35 | 213 | 0 | 0 / 0 | 39,122 |
| Training-selected paired value | 352 | 35 | 213 | 0 | 0 / 0 | 39,122 |
| Training-selected detector score <0.10 | 357 | 15 | 228 | 21 | 5 / 0 | 40,364 |
| Always defer once if eligible | 304 | 32 | 264 | 382 | 11 / 59 | 45,672 |
| Reliability <0.50 (sensitivity) | 354 | 30 | 216 | 5 | 2 / 0 | 39,430 |
| Reliability <0.80 (sensitivity) | 357 | 22 | 221 | 13 | 5 / 0 | 39,717 |
| Reliability <0.95 (sensitivity) | 339 | 25 | 236 | 87 | 5 / 18 | 41,677 |

Among 387 proposals from 600 official jobs (400 explore, 200 approach), 382 had a distinct next view and an action remaining. The detector gate retained all 352 successful jobs, corrected five mistaken reports and replaced 15 more mistaken reports with an unresolved deadline. Its completed-report precision rose from 91.0% to 96.0%; it consumed 1,242 extra actions (median 68 among 21 deferrals). In Home 010, correct searches held at 140 and 11 wrong reports became deadlines. In Home 015, the number correct rose from 212 to 217. The five repairs included three exploration and two approach jobs. They began at five distinct physical starts but encountered the **same erroneous fruit-snack candidate frame**, and ultimately signed at two correct frames. For one exploration assignment (index 349), a wrong signature at step 19 with detector confidence 0.00179 became correct at step 42. Among 581 distinct home–target–start combinations, the counts went from 334/35/212 to 339/15/227. The 600 catalog rows include 19 repeated combinations. [Full breakdown](expected/results.json) · [Shared-error and duplicate-start audit](expected/start_audit.json)

## Frozen transfer to unfamiliar targets

The independent evaluation workload uses the 1,300 exploration and 630 approach assignments for unfamiliar control goals in new scans of three homes from training. It shares no target or scan with the 600-job discovery cohort. These five objects already have upstream detector classes. This transfer tests changed goals and layouts within AVD. The author accepts some alternate granola package instances. We scored each trajectory using both the official alias list and the precise requested identity. [Prespecified transfer protocol](TRANSFER_PROTOCOL.md) · [Source cohort](../avd_recurrent_transfer/REPORT.md)

| Policy | Official correct / wrong | Exact correct / wrong | Open | Deferrals | Exact gained / lost | Actions |
|---|---:|---:|---:|---:|---:|---:|
| Published termination | 354 / 541 | 338 / 557 | 1,035 | 0 | 0 / 0 | 154,925 |
| Frozen detector <0.10 | 342 / 390 | 327 / 405 | 1,198 | 384 | 15 / 26 | 172,844 |
| Always defer once if eligible | 274 / 322 | 258 / 338 | 1,334 | 894 | 27 / 107 | 189,558 |

| Physical home | Jobs | Official correct, original → gate | Exact correct, original → gate | Exact gains / losses | Wrong exact, original → gate | Open, original → gate | Extra actions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 | 600 | 85 → 74 | 84 → 74 | 1 / 11 | 222 → 186 | 294 → 340 | 5,024 |
| 003 | 730 | 66 → 55 | 51 → 40 | 4 / 15 | 94 → 69 | 585 → 621 | 3,676 |
| 005 | 600 | 203 → 213 | 203 → 213 | 10 / 0 | 241 → 150 | 156 → 237 | 9,219 |

The original policy proposed a box in 895 jobs; 894 were eligible. The detector gate’s 384 deferrals required 17,919 extra actions (median 30 among deferrals). Under strict matching, 15 wrong reports became correct and 145 became open; 18 formerly correct reports timed out and eight became wrong. Under source-compatible matching, the gate gained 14 and lost 26 correct jobs. Of the 1,885 distinct physical starts, all 15 strictly recovered and all 26 lost starts were distinct. Recovered starts passed through seven first-proposal views spread across all three homes; losses passed through five first-proposal views in two homes. On exploration job 612 in Home 003, the agent declined a 0.00017-confidence toothpaste report at step four and reported the correct target at step seven. On exploration job 52 in Home 001, it declined a correct hot sauce report at step five (0.0171 confidence) and timed out. The two outcomes have the same policy explanation and opposite task value. [Transfer results](expected/transfer_results.json)

For a user-defined utility with correct-name rewards of one, wrong-name loss w, unsigned deadline value zero and per-action cost c, the observed change in total utility is 5 + 20w − 1,242c on familiar targets and −11 + 152w − 17,919c on unfamiliar targets. No user cost or physical latency was measured. The benchmark’s success-only objective sets w and c to zero and therefore changes sign across cohorts.

### Per-house utility under strict instance matching

The table reports the exact coefficients of the measured gain ΔU = Δcorrect + wrong reports avoided × w − extra actions × c. Equality gives indifference. At any fixed w, the gate gives greater utility for c below (Δcorrect + wrong reports avoided × w) / extra actions. At zero action cost, a negative boundary means every nonnegative wrong-report loss favors the gate. No exploratory choice of w or c changes the frozen actions.

| Goal condition and home | Δcorrect | Wrong reports avoided | Extra actions | Strict benefit at c=0 when w exceeds |
|---|---:|---:|---:|---:|
| Familiar, 010 | 0 | 11 | 703 | 0 |
| Familiar, 015 | +5 | 9 | 539 | −5/9 |
| Familiar, both | +5 | 20 | 1,242 | −1/4 |
| Unfamiliar, 001 | −10 | 36 | 5,024 | 5/18 |
| Unfamiliar, 003 | −11 | 25 | 3,676 | 11/25 |
| Unfamiliar, 005 | +10 | 91 | 9,219 | −10/91 |
| Unfamiliar, all three | −11 | 152 | 17,919 | 11/152 |

The aggregate counts success per official assignment. The five homes are a small clustered sample. The thresholds are algebraic identities on those jobs, without an estimate of population uncertainty or cross-site preferences. [Machine-readable exact coefficients, source counts and price boundaries](expected/utility.json)

## Source checks

The actor uses only original camera/graph features, target options and its actual history. All 600 baseline action sequences matched the previously sealed original reference, including a batch-shape correction needed to resolve one floating-point near tie. The first-run outcomes and training fit were preserved. A second implementation drove 57,544 action events in the author’s environment and reproduced 4,800 method–job judgments. A native TF1 graph restoration exactly reproduced 1,058 actions on 11 complete stress paths, including nine independent signature deferrals. [Batch alignment](BATCH.md) · [Native environment](expected/verification.json) · [Native graph](expected/native_verification.json)

For transfer, the actor ran from a label-stripped source tree. All 1,435,553 original full-reader action codes across 16,332 source starts matched the previously sealed source. The source environment replayed 210,147 actions on 2,753 distinct physical paths and reproduced all 5,790 method–job results under both scoring rules. A separate CPU session restored the author’s TensorFlow graph, generated original observations, and took all 651 actions on nine gain/loss paths with nine deferrals. [Transfer environment check](expected/transfer_verification.json) · [Transfer original graph](expected/transfer_native_verification.json) · [Reproduction commands](REPRODUCE.md)
