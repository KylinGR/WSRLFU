# Can a preview that cannot see the cargo improve a later signed receipt?

Run `python reproduce_belief.py` from the release root with Python 3 and NumPy. This offline entry independently solves the fitted finite-horizon beliefs (both contracts and priors), replays all calibrated policies on the 72 held-out layout trees, verifies each outcome count, expected loss and layout interval, and checks an optimistic retrospective bound. The compressed fit/test records contain only losses, symbols and native times; policies retain the original published POUCT choices. No model is retrained on formal layouts.

The original physical stage contains 864 calibration integrations and 1,728 complete held-out branch integrations across 72 new layouts. There are 288 additional native online integrations across the first 18 layouts with the two exact and two 4096-simulation POUCT controllers. Setups and attempted motor/observation failures are counted. PNG images are actual simulated head-camera exposures; tracks include full floating-base motion and contact-bearing elevator motion. The public editor table and figure use independent test episodes. This custom virtual facility uses marked cargo; it is not evidence from a physical Go2.

For all original images and tracks, obtain `belief-window-native-v1.tar.gz` from the associated release and check its SHA against `studies/window_belief_search/public/asset.json`. From the release root run:

```bash
python studies/window_belief_search/restore_native.py /path/to/belief-window-native-v1.tar.gz /new/path/for/native
python /new/path/for/native/native_audit.py
python /new/path/for/native/geometry_audit.py
```

Compare each resulting JSON with the study's committed audit. The audit needs NumPy, SciPy and Pillow. To rerun the official solver from scratch, the source distribution and Linux CPython 3.10 wheel for pomdp_py 1.3.5.1 accompany the public code; `search.py` calls `pomdp_py.POUCT`. For simulator integration use the existing v4 MuJoCo/ONNX Go2 dependencies and fetched robot assets. Native collection uses `collect.py fit`, followed by `fit.py` in a fresh work copy without held-out raw directories/evaluation lock, then `collect.py test` and `collect.py online`. Preserve the pre-existing acquisition lock. The default numerical path uses no simulator, downloads or third-party model weights.

The uncompressed fit_records.json is also supplied so that the original evaluation and replication locks can verify the calibration inputs before an optional fresh native run. The default numerical check and full native archival remeasurement have both been tested from a new directory.

With the native environment and released wheel installed, run `python studies/window_belief_search/replay_solver.py` to replan all 440 public histories across the two priors, two objectives and two simulation budgets. This independently reproduced every original search action under a fresh Python hash seed.

A separate implementation check invokes the original solver only after each actually purchased camera view arrives. The first six original layouts, both notices, types and contracts yield 48 native reruns (`live_pouct.py`). Across 104 planning calls, each with 4,096 simulations, all choices and complete sensor/physics trajectories matched their precomputed-history equivalents. The supplementary event logs and live search timings are retained in public/live_pouct_episodes.jsonl.gz and live_pouct.json. Their PNG and motion bytes are identical to the paired online episodes in the main native asset. These repeated trials do not add independent test layouts.
