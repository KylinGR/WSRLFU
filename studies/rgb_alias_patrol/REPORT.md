# Full frontal photographs, different opportunities to verify

A two-storey simulated Go2 bought the same initial photograph, frontal photograph, 1.02 m side movement and side exposure on every run. Each independent nuisance setting appeared with both wing positions and both freight classes. Fitting used 18 settings and 216 branches. The held-out test used all 60 fresh settings and all 720 branches. In each of 240 issued orders, the policy could finish, wait upstairs or return downstairs for a qualifying exposure. Every run contributed its actual time and outcome.

| Held-out paired optical and motor check | Result |
|---|---:|
| All four worlds had identical full ground photograph | 60/60 |
| All four worlds had identical full frontal photograph | 60/60 |
| Side photograph changed with the wing in both cargoes | 60/60 |
| Side photograph stayed identical across cargoes for both wings | 60/60 |
| Changed side-image pixels per curtain-pair image, min/median/max | 14,832 / 16,580 / 18,208 of 49,152 |
| Target mesh pixels occurred in a ground/front/side exposure | 0/2,160 exposures |
| Acquired pose and time identical in all 12 runs, ground/front/side | 60/60/60 of 60 |
| All 12 motor-prefixes identical before side movement / before continuation | 60/60 of 60 |
| Native trajectories completed | 720/720 |

The frozen upper berth-marker bit was positive in 120/120 clear-wing orders and 0/120 blocked-wing orders. Full-array differences above compare matched states. Their magnitude does not measure generalization by an arbitrary cross-layout image classifier. The actual calibrated policy consumes the fixed marker bit. Its input includes purchased stills through the corresponding encoder and the common dispatch schedule. The optical result is scoped to the complete purchased still images at the designated poses. The separate 20 ms audit compares generalized positions and velocities, body and pan commands, control-clock times and actuator signals at tick entry/exit through each shared prefix.

| Fixed-side policy | Mean seconds plus reporting loss | Supported / 240 | Abstentions / failures / wrong or unsupported |
|---|---:|---:|---:|
| Masked, calibration-fitted | 54.18 | 240 | 0 / 0 / 0 |
| Sees side photograph, calibration-fitted | 46.35 | 240 | 0 / 0 / 0 |
| Optimistic shared-route masked lower bound | 54.18 | N/A | N/A |

The registered mean improvement was **7.83 s (95% CI 7.79–7.88)**. Positive/negative/tied layout differences were [60, 0, 0]. Independent enumeration compared all 81 continuation/report programs per observation group and reproduced the projected policy losses on every test layout. Route counts by shutter are reported in independent_decisions.json. The optimistic masked lower bound minus the fitted sighted policy was **7.83 s (95% CI 7.79–7.88)**. Both improvements are paired across layouts with stratification by storey height. The core estimand conditions on the side movement already being paid. Choosing to buy that initial motion requires a separate cost comparison.

For the optimistic bound, give a masked policy the actual nuisance realization and cargo identity, the complete branch costs in both wing states, and a perfect terminal reader wherever a purchased photograph passes the station and mesh requirements. It still must select a shared continuation across the two indistinguishable wing states. Randomizing between routes yields a convex combination of their mean losses and cannot improve on the best common route in each nuisance/cargo pair. This comparison covers arbitrary features of the matched pre-side pixels, elapsed time and even the additional information just granted. An extra camera during transit, a map containing the wing position or a forecast of the wing state would change the experiment.

## Apparatus and first-layout illustration

The original geometry leaked 5,976–8,976 frontal pixels across the four development shutter pairs despite the compressed frontal symbol. A first wide material panel interfered with the landing gate in all 16 developer runs. A narrower, 1.04 m wide stationary opaque panel allowed the gate to travel, with one intensity-step discrepancy in one frontal pixel in two layouts. MuJoCo used different automatic scene extents (13.149/12.058 m in the first pair). Freezing the drawing extent to 14 m and center to (0,1,1) produced constant near/far clipping at 0.14/700 m. Both 48° cameras kept their original 256×192 resolution. Fog, shadows and reflections were disabled in both implementations. The configured but inactive fog range is 42–140 m under fixed extent. No image was masked, repainted, quantized or replaced in this optical manipulation. The controller-level masked comparator suppresses access to the purchased side observation. [MuJoCo visualization map](https://mujoco.readthedocs.io/en/stable/XMLreference.html#visual-map)

The displayed setting is 1540300001, the first formal seed. Four extra live executions chose their own continuation from the purchased side symbol in the running simulator. All 4/4 reproduced their selected full native path, cargo declaration and RGB hashes. The original PNGs, per-panel array and file hashes, and exact zoom bounds accompany the figure. No physical robot deployment is part of this experiment.
