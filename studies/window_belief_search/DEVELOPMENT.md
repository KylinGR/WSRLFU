# Engineering pilot records

All five iterations used only the same three development layouts, 1511100001–1511100003. Each tried two item types, two release notices, and four complete branches (wait/downstairs, from front or via the side). The formal geometry and reader were locked only after these checks.

| Development directory | Completed / attempted | Observation |
|---|---:|---|
| dev_initial_pose_reset | 0/48 | Updating model constants reset the initialized robot pose. The controller exhausted its walking budget. The fixed reset preserves the physical pose, velocity and applied control. |
| dev_far_side_occluded | 48/48 | A rightward side waypoint exposed a cargo surface in one rack configuration, with only one visible berth marker. The old readout required two markers and withheld a visible target. |
| dev_left_gate_limit | 24/48 | The opposite side movement reached a closed gate and timed out on all 24 side attempts. The direct front branches completed. |
| dev_back_of_balcony | 48/48 | A recessed position was reachable, but the foreground deck occluded the diagnostic view. |
| dev | 48/48 | Returning to the reachable rightward waypoint and adding a fixed one-bollard RGB crop recovered a usable berth and class symbol. The signed receipt still used an independent minimum of 20 true mesh pixels and the physical carriage position during scoring. |

The 240 unselected development episode summaries are retained in public/development_episodes.jsonl.gz. They are descriptive engineering evidence and contribute zero observations to calibration, testing, confidence intervals or the independent precision replication. The optional native archive contains all formal integrations; historical development photos/trajectories are not needed to reproduce the formal outcomes.
