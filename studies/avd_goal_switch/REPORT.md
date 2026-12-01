# Which facts about an old image become relevant when the robot receives a new goal?

At one observed Home 001 position, a Quaker-bar search inherited one of two physically recorded past camera views. The old bar had an author box in one view and none in the other. Both histories authorized the same next camera movement for Quaker. We issued new counterfactual work orders at their shared current view. When searching for a Nature Valley almond bar, the native controller took six matching camera moves and signed the same correct box, with strict IoU 0.874. When searching for canned tuna, it turned counterclockwise under one inherited history and moved left under the other. The first used all 124 remaining actions without reporting; the second signed the correct tuna at step 37, IoU 0.586. The full restored source graph reproduced all four carried-state paths, as well as their reset controls. The initial actual AVD job is approaching row 49. Both origins are captured at the same station; retaining their first turn direction would identify them. Old semantic visibility is a documented distinguishing fact about those images. Its individual causal contribution to hidden state, separate from all the other visual differences, has not been identified. [Measured original-source outputs](expected/witness.json) · [Matched-goal comparison](expected/unfamiliar_scope.json) · [Original graph check](expected/unfamiliar_scope_native.json)

## Population, timing and information available

The eligible original job had to move genuinely to a second captured frame, have at least two real first views reaching it with the same old detector bit, and have unanimous next physical behavior under the original name. The robot sees its old-target view once, issues its original move, then processes the actual new-target observation at the current frame once. All three LSTM cells and hidden outputs carry forward. Reset discards them while keeping the same new-target observation, episode clock, and future operator. Subsequent movement follows the native DRQN. We evaluated every other official target requested in the same source home, always treating the next 124 actions as the remaining budget. We separately measured alternative old views alongside the actual official start so “could need the old history” denotes exact reference emulation, not evidence that physically revisiting an object would improve reward. The original AVD work orders, images, movements, software and model are genuine; these within-episode target changes were constructed for this study. [Registered protocol](PROTOCOL.md) · [Original release](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)

| Task population | Two previously held-out homes, familiar targets | Three rearranged homes, unfamiliar targets |
|---|---:|---:|
| Original work orders | 600 | 1,930 |
| No first displacement | 68 | 117 |
| Old predecessor already identified | 318 | 1,067 |
| Old next behavior already divergent | 116 | 238 |
| Eligible original work orders | 98 | 508 |
| New-target dispatches | 98 | 1,732 |
| Distinct old-history class and new-goal combinations | 92 | 1,547 |
| New target requires an immediate distinction among histories | 39 | 282 |
| New next action common, later decisions diverge | 49 | 1,031 |
| New full suffix common (correct / wrong / deadline) | 10 (7 / 1 / 2) | 419 (131 / 129 / 159) |
| Strict new success depends on predecessor | 28 | 106 |
| New full suffix common and correct with opposite original annotation | 4 | 44 |
| Old full suffix already common, new first action diverges | 7 of 19 | 77 of 501 |
| Carry correct / wrong / open; new-target actions | 45 / 8 / 45; 7,239 | 277 / 424 / 1,031; 149,180 |
| Reset correct / wrong / open; new-target actions | 42 / 13 / 43; 7,166 | 273 / 467 / 992; 145,364 |
| Reset gains / loses strict successes relative to carry | 10 / 13 | 52 / 56 |

| Source home | Switch work orders | First behavior diverges | Whole suffix common | Carry / reset exact successes |
|---|---:|---:|---:|---:|
| 010 | 62 | 23 | 7 | 21 / 18 |
| 015 | 36 | 16 | 3 | 24 / 24 |
| 001 | 429 | 69 | 142 | 66 / 70 |
| 003 | 832 | 104 | 134 | 25 / 20 |
| 005 | 471 | 109 | 143 | 186 / 183 |

The two distinct physical-home cohorts use different targets and calibrated source archives. Physical output is the next destination or SIGN at the current frame; if the goal name changes, identical reporting operations can nevertheless refer to different objects. Signed outcomes use the precise requested object and the native strict overlap threshold. All issued search operations are on recorded image graphs; the checkpoint was not specifically trained for midmission replacement, and this is a test of its behavior, not a training comparison. One of the two cohort totals happens to have 282 differences for two logically different questions: how often varying the old origin changes the next new-target action, and how often the actual recorded origin's next action changes when retasked. The matching marginals reflect different pairs; see the separate result keys. [Discovery aggregate](expected/familiar_results.json) · [Transfer aggregate](expected/unfamiliar_results.json)

## Two different new objects at exactly the same decision

For three homes, all pairs of different new names give 2,148 work-order–goal pairs (1,923 distinct history-class–goal pairs). In 380 pairs only one of the two names immediately splits the original histories (338 distinct class–goal pairs). In 38 pairs the other name leads to a completely shared accurate trajectory (34 distinct class–goal pairs). Fifteen of these 38 additionally have opposite old target annotations (14 distinct class–goal pairs). The two familiar-target homes have only one alternate task per room, hence zero two-new-goal comparisons. These denominators overlap origins, viewpoints and properties. The 38 counts cannot be used as independent camera or site replications. A second source example from familiar Home 010 found that the old Coca-Cola trajectories were identical throughout: after a switch to syrup at camera 492, one prior state signed correctly in 11 new actions and the other timed out. [Timing of secondary registration](COMPARISONS.md) · [Discovery scope](expected/familiar_scope.json) · [Transfer scope](expected/unfamiliar_scope.json)

Retaining the old issued discrete command as well as the arrival and detection bit, a post-registration control, leaves four ambiguous familiar-target switches, one of which splits immediately, and 93 unfamiliar-target switches, 12 of which split immediately. The latter include 129 registered pairs of different new goals, of which 27 have distinct immediate information needs. Zero of these 129 combine a full common correct trajectory with immediate disagreement on the other goal. For eight switches with opposite old annotation under this stronger information set, none splits immediately. The headline sample precisely identifies which previous action information is being suppressed. [Familiar control](expected/familiar_commands.json) · [Unfamiliar control](expected/unfamiliar_commands.json)

## Reproduction

The actor-side data directories withhold all annotation box fields. Source environment execution checked 27,906 actions across 362 different origin-interface paths on the two-home set and 559,070 across 6,196 on the three-home set. Restoring the original TensorFlow CPU meta graph reproduced 32 complete selected paths and 2,097 post-switch actions in the first cohort, and 32 paths and 1,050 post-switch actions in the second. Separate native runs cover the two matched optical histories and each alternative goal. For the reported two-new-goal example, eight full carry/reset paths with 269 post-switch plus eight old-target actions were exact. The command graph check and terminal IoU source check are independent of the GPU implementation. [Rebuild and verification commands](REPRODUCE.md)
