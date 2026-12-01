# When can an actual recurrent robot delay recovering its first view?

We used the original 600 held-out-home starts in Schmid et al.'s two mobile-camera search suites, the original trained DRQN weights and the original legal movement graph. We sealed 125 policy actions per distinct initial feature sequence before scoring. The controller can attempt the named box; unresolved searches end at 125 actions. Driver code ends a trial on its first proposed box, even on error. The underlying environment alone would allow further attempts. We evaluated both rules. The top-level driver's 352 successes include 222 of 400 exploration starts and 130 of 200 approach starts.

| Collected at step two | Exploration (400) | Approach (200) | All (600) |
|---|---:|---:|---:|
| Real first displacement to a new camera view | 378 | 154 | 532 |
| Two or more previous views compatible with that arrival | 126 | 88 | 214 |
| Same next operation without recovering previous view | 57 | 41 | 98 |
| Entire remaining trial faithful without recovery | 9 | 10 | 19 |
| Correct signed target reached without recovery | 8 | 9 | 17 |

The historical summary retains only whether the requested target had a candidate in the first frame, in addition to knowing that the agent arrived through a nonzero displacement. The robot knows its current view and target. The incoming movement and previous camera identity were erased. Each allowed previous frame had to lead to this arrival under the *same trained policy* from zero state. This candidate set is based on possible camera starts throughout the source home. The 600 evaluation dispatches alone need not supply all alternatives.

Across the 600 dispatches, 67 immediately proposed and one attempted a movement that left the camera in place. Of the 532 real arrivals, 318 uniquely determine the previous frame and are counted separately. The remaining 214 admissions represent 35.7% of all 600 jobs. In 98 of the 214 (45.8%, or 16.3% of all jobs), all alternatives select the same next physical operation. This is a real displacement in 95 and a named proposal in three. For 75 jobs the common continuation spans at least two operations. In 116, the next operation already depends on the earlier frame. A full previous-frame restore at the first disagreement preserves all 600 original behaviors; no rollout can recover that divergent choice from the given summary alone. For the 214 genuinely ambiguous arrivals, the exhaustive set permits 1,488 common subsequent actions in total. Two of the 19 complete-agreement jobs time out; the other 17 find the requested target. Resetting the recurrent state at arrival changes the full remaining trajectory on 203/214, including 92 immediate divergences.

The top-level driver records 352 successful proposals, 35 wrong proposals and 213 step limits in 39,122 actions. Permitting failed attempts as the environment allows instead gives 361 successes, 239 step limits and 1,094 wrong attempts in 41,296 actions. Each native step's physical successor and both termination conventions were separately checked with the unmodified original environment (80,418 transitions). These denominators count work orders and repeated starts, not independent homes. There are two test homes and three target identities. Offline enumeration uses the original finite map, old features and exact policy to determine possible completions. This experiment establishes information sufficiency under that interface; it does not claim an online memory or latency advantage over saving the recurrent state.

A separate long-horizon check drove the original TensorFlow graph through the original environment. Across 12 official dispatches, all 824 actions and successor views and all 12 terminal results agreed with the full ported traces. This included eight successes, one wrong first proposal, and three timeouts. Eight cases were chosen without using terminal results, and four additional cases stressed long or distinct outcomes. [Independent long-horizon verifier](graph_long_check.py) No original images, checkpoint or per-view features are distributed here. [Original environment, driver and official search starts](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)

## Reproduce

Once the study workspace contains the two original AVD feature directories and the converted official checkpoint, run the native collector, scorer and original-environment replay. Set DATA to the directory containing Home_010_1 and Home_015_1, and REPO to the pinned author checkout. A PyTorch GPU environment runs the collector. An ordinary Python environment with NumPy and SciPy suffices for the final native environment check.

    python official_jobs.py collect "$REPO" "$DATA" "$WEIGHTS" "$OUT/official_routes.json.gz"
    python official_jobs.py audit "$REPO" "$DATA" "$WEIGHTS" "$OUT/official_routes.json.gz" --out "$OUT/official_results.json" --details "$OUT/official_jobs.json.gz"
    python check_official.py "$REPO" "$DATA" "$OUT/official_routes.json.gz" "$OUT/official_jobs.json.gz" "$OUT/official_verification.json"

## Keeping the previous motor command changes the result

An inexpensive baseline records the incoming command (at most three bits for six movement choices). The known motion graph and the original greedy policy then identify the predecessor on 527/532 eligible arrivals. All five genuinely ambiguous cases still authorize the next operation; two preserve every action until termination, including one successful proposal. Overall 529/532 arrivals can finish with identical behavior without ever consulting the old frame. Adding its old proposal flag changes none of these counts.

| Retained from the previous step | Unique origins | Multiple origins | Must restore before issuing the next action | All remaining full-policy actions identical |
|---|---:|---:|---:|---:|
| Neither metadata field | 299 | 233 | 123 | 318 |
| Target proposal flag (one bit) | 318 | 214 | 116 | 337 |
| Motor command (up to three bits) | 527 | 5 | 0 | 529 |
| Motor command and proposal flag | 527 | 5 | 0 | 529 |

The 98 genuine one-step agreements of the proposal-only condition describe intermittent or withheld movement histories. A robot with reliable command logs and this finite known transition map can usually recover the exact reference origin from those cheap inputs. Unique origins in the last column are reconstructible identities, not examples of distinct sources authorizing a common action. [Registered control](EGO_CONTROL.md) · [Machine-readable results](expected/ego_controls.json)

    python official_jobs.py collect "$REPO" "$DATA" "$WEIGHTS" "$OUT/official_wide.json.gz" --all-directions
    python ego_control.py "$OUT/official_routes.json.gz" "$OUT/official_wide.json.gz" "$OUT/official_jobs.json.gz" "$OUT/ego_controls.json"
