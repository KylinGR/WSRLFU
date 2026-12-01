# What can a robot leave unknown until later?

A two-floor Go2 patrol must obtain a current photograph of a moving delivery to sign its name. It can consult two dated camera maintenance records. In the registered main condition, calling the archive at the upper decision point takes no time. Calling it after the lateral movement takes 12 simulated seconds, and either call costs 8 seconds-equivalent. A 0.15 chance of a changed shutter is an experimental intervention. The archive continues to report the earlier state faithfully.

Across 12 held-out layouts the time-aware controller signed correctly on 55.0% of the weighted test cases, compared with 42.5% when future retrieval was planned as free and billed at execution. Its average loss fell from 100.159 to 87.355 seconds-equivalent. One-step value of information reached the same 87.355. Two registered physical patrol failures remain in the denominator. All 48 otherwise matched wing, cargo and layout combinations yielded an eligible downstairs view with an open camera immediately after the side look; inserting the later 12-second lookup lost the exposure in all 48. The cargo, camera images, robot movement and independent layout unit are shared by these comparisons.

A source-specific robust policy can execute the entire trip with the two historical reliability parameters undisclosed. The reference specified the actual archive rights, fees and deadlines for every comparator. Four registered settings, 28 forced-first or unrestricted games, 196 checks on the fitted action values, a 12-layout transfer test and 24 additional native executions are available. Mixture weights select whole feedback plans at dispatch. Their signed claims still require current evidence. A separate checked solver enumerates the reachable first actions in 13 size regimes. [Priced patrol](studies/priced_archive_patrol/REPORT.md) · [Unknown reliability](studies/implementable_regret/REPORT.md) · [Scaling](studies/recourse_scaling/REPORT.md) · [Early read capacity](studies/branch_price_frontier/REPORT.md)

An independent optimization builds the complete observation-and-action tree from the original paths. It compares the best deterministic history-dependent strategy to a strategy allowed a private random draw over whole trips. In the primary setting, the globally optimized fitted excess loss is 10.168 deterministic and 6.765 randomized. On the twelve held-out layouts the corresponding maximum excess over the seven declared shifts is 10.297 and 6.909. These figures compare against a controller that knows the two shutter rates. The comparison requires the declared sensor interface and an expectation over the private draw. [Complete-policy comparison and independent dispatch audit](studies/sequence_policy_audit/REPORT.md)

Removing permissions one at a time asks which archived fact can be left inaccessible. With both camera mismatch rates fixed at 0.15, removing all access to the upper camera's history costs zero on both training and held-out layouts. When the two rates are undisclosed, the same restriction adds 0.220 to the optimal training-model worst-case excess loss and 0.227 to the maximum across the seven held-out shifts. Removing the lower camera history instead adds 4.359 and 4.396, respectively. Only allowing both records before the side view has zero cost in the primary service. When a post-view lookup is also instantaneous the same restriction costs 2.005 and 1.967. The numerical runner checks all 32 permission-restricted games, eight nominal controls and 651 positive action realizations. The protocol fixes information rights and costs for each comparison. [When can the robot give up access to a dated fact?](studies/archive_permission_value/REPORT.md)

## Replay the simulated measurements

Run from a new checkout at the v7 tag. The numerical runner uses Python 3.10+, NumPy, SciPy and Pillow with system curl. Development used NumPy 1.26.4, SciPy 1.15.3 and a Linux host. The runner downloads the release's simulation archive, checks every SHA-256 digest, and copies the analysis to a separate directory. The frozen scores in the checkout remain available for comparison. Pass an empty directory to keep the reconstructed outputs.

```sh
python3 -m pip install -r requirements.txt 'pillow==12.0.0'
python3 reproduce_what_can_wait.py simulation --work ./v7-results
```

The ZIP has 2,570 program-generated simulation observations, JSON logs, PNG exposures and NPZ motion or carriage traces. It contains 576 training and 1,152 held-out branch integrations, observations from 72 independent live executions plus 24 separate deployments of sealed policies, and two development traces. Cargo and shutter variants at an attained terminal pose share their trajectory. Use an existing download by passing `--asset /path/to/WSRLFU-v7-go2-observations.zip`. The size sweep's generic optimizer includes guarded sizes and timeouts. To repeat those time-dependent measurements on a Linux host separately, run `python3 reproduce_what_can_wait.py scaling --rerun-timings --work ./v7-timing`. The default numerical command checks the recorded bounds, independent policy witnesses, and previously measured physical branch comparisons. [Simulation asset and member hashes](WHAT_CAN_WAIT_OBSERVATIONS.json)

## Reintegrate the robot and cameras

With an EGL-capable runtime, the following command builds another copy of the controller and downloads the pinned upstream robot assets. It calls MuJoCo afresh on the illustrated delivery with three policies, then runs two independently chosen two-source controllers. It verifies the new image arrays, carriage and robot trajectories, and decision histories against the supplied evidence on a matching renderer. The upstream fetch checks every required model, runtime and gait weight against the pinned upstream revision.

```sh
python3 -m pip install -r requirements-onboard.txt
MUJOCO_GL=egl python3 reproduce_what_can_wait.py native --work ./v7-live
```

Graphics drivers can affect pixel hashes. The work directory keeps both the new episodes and the exact reference observations for inspection. The full native pipeline is documented with the study, including how to recompute every fit and test branch. [Native reproduction instructions](studies/priced_archive_patrol/REPRODUCE.md) · [Robot and controller attribution](THIRD_PARTY.md)

## Recompute the camera and archive sensitivity analysis on physical recordings

In the OpenLORIS office, planning with a partial archive and a complete archive selected the same 174 recorded stations, using 2,403 and 4,438 cold historical lookups, respectively. Of 114 current laser claims by the partial procedure, separate regional depth-camera evidence agreed on 45, disagreed on eight and did not settle 61. Another 60 jobs withheld a claim. The recordings measure sensor outcomes along trajectories driven by the original team. On the broader four-scene panel of 479 legal work orders, allowing one calibration change and all three sensor-interpretation settings reduced common-optimality certificates to 189 for the shared-source calculation and 129 under separate bounds. [Office independent imager](studies/office_cross_sensor_policy/REPORT.md) · [Sensitivity](studies/uncertain_source_regret/REPORT.md)

Use Python 3.10+, NumPy, SciPy, OpenCV, Matplotlib and system curl. The field entrypoint rebuilds the precursor laser study as needed. It reads the original public release at its pinned revision and fetches the author-provided depth-bearing data by byte range. Store this cache in a persistent directory outside the empty work directory. Approximate native source volume is 1.14 GB for the precursor laser ranges plus camera ranges. A warm laser cache from the registered-station reproduction can also be reused.

```sh
python3 -m pip install -r requirements.txt 'opencv-python-headless==4.10.0.84'
python3 reproduce_what_can_wait.py field --cache ./loris-cache --work ./v7-field
```

OpenLORIS distributes its recordings under CC BY-ND 4.0. The code reconstructs dated coordinates, per-query decisions and native frames locally from the original publisher. The distributed office files contain code, the frozen protocol, validation hashes and aggregate study statistics. The independent depth verifier recomputes pixel evidence on 1,149 target/station measurements from 89 original depth frames. The consistency calculation checks 6,240 linear programs and 480 exhaustive small cases. [Original OpenLORIS access](https://github.com/lifelong-robotic-vision/OpenLORIS-Scene/blob/master/download.md) · [Original Segway source revision](https://huggingface.co/datasets/shixuesong/openloris-scene/tree/cbc03108723d08322b23d0338680bffa9404cce9)


The same field command also trains and checks two-observation policies on the original laser capture. At dispatch a policy may leave the sign open, request the early station or wait for the late station. After an early reading it can request the second station. All 102 training pairs and 479 eligible evaluation pairs use physically measured returns and traversal intervals. Missing-packet interventions at each station are simulated under seven prespecified rate pairs. Six fee and transit-time settings include a simple rule that buys the second reading only if the first yields no usable sign. At the primary fee the fully flexible policy never buys the second observation. At the low fee it improves the held-out worst excess from 0.1069 for a one-station policy to 0.0348. The simple midpoint and fallback-on-missing policies both reach 0.0239 there. The independent check recomputes 630 aggregate quantities directly from the data. [Two-station report](studies/two_station_disclosure/REPORT.md)

## Reopen an older location only when the question needs it

A Toyota HSR recorded named household objects across 26 visits to five indoor room areas. A current-position request and a displacement request can start with the same observed object. Of 169 tickets, 117 obtained a current position. All 117 answered the present-location question using the new position alone. Measuring a 0.25 m displacement threshold with the registered 0.05 m allowance required 49 precise historical reopens starting from a 0.5 m grid, yielding the same displacement classifications as opening all 117. Retaining every old coordinate at ingest also reproduced the answers with zero reopens, using 2,704 bytes of additional coordinate values. In the separate raw-depth check zero of five old anchors supported a robust physical disappearance under all seven coordinate offsets. The source trajectories and object annotations are supplied by the original research team. [HSR report and sensitivity checks](studies/obchange_reopened_positions/REPORT.md) · [Original TU Wien dataset and license](https://researchdata.tuwien.ac.at/records/y3ggy-hxp10)

Fetch the original publisher's ObChange.zip and the two unmodified Kitchen ROS1 bag members. The study guide gives the source URL, byte counts and range downloader. The command below regenerates and verifies the coordinate and policy results, and independently decodes 1,339 depth-frame, position and offset combinations. It needs around 5.67 GB of source data. The repository distributes the study code, small aggregate exhibits and frozen protocols. [Publisher download and extraction instructions](studies/obchange_reopened_positions/REPRODUCE.md)

```sh
python3 -m pip install -r requirements.txt 'rosbags==0.11.11'
python3 reproduce_what_can_wait.py obchange --obchange-zip /path/to/ObChange.zip --kitchen-bags /path/to/kitchen-bags --work ./v7-hsr
```

The [three-visit HSR figure generator](studies/obchange_reopened_positions/make_hsr_bigroom.py) produces projections from the original point clouds. It can also verify the clock times against native ROS message prefixes. See the HSR reproduction guide for the command and credit.

The root SHA-256 list covers the v7 study files, simulation-archive manifest, entrypoint and this guide. Run `sha256sum -c WHAT_CAN_WAIT_FILES.sha256` from the repository root.
