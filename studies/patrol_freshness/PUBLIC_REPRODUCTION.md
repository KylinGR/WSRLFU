# Reproduce the time-valid patrol

This study asks the Go2 to report the same lower-floor predicate at two times. It reads the original lower-floor state, rides upstairs, buys an optical reading of its two maintenance indicators, and chooses whether the current question needs a costly return. The independent replay reconstructs every beam from its origin, direction, range and registered gauge geometry.

Run these commands at the root of this repository with Linux and Python 3.10. The first command group needs only NumPy. It downloads a single 18,421,601-byte release attachment, verifies all 284 members, runs the preregistered paired calculation and independently audits all sensor/trajectory records. The eight policy rows replay two routes per layout. Separate genuinely active runs (two per layout) are checked against those routes.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python reproduce_freshness.py
```

For a specific release use `--release-tag TAG`. For a previously downloaded attachment use `--from-directory DIRECTORY` instead. The archive has SHA-256 `e02a82d0cde4199791cd8bcbc8166b2b601441314f6da0a3d5e7f907274ac5d3`. Its six development layouts, 128 independent test layouts and 16 raw counterfactual intervention records are all author-produced simulation data. No externally sourced controller, mesh, camera frame or robot dataset is part of the archive. [Per-file inventory](release_data.json)

The optional native check also re-integrates two layouts' four registered routes each, compares every recorded event and trajectory sample, and executes the 32 supplementary counterfactual missions. The latter use 12 CPU processes. This command calls the existing common setup for the original locomotion motor and geometry. It retrieves both directly from their authors and validates their pinned hashes.

```sh
python -m pip install -r requirements-physics.txt
python fetch.py go2
python reproduce_freshness.py --physics
```

This extension uses the existing first-party sources under `studies/matched_station_move`, `multifloor_patrol`, `pan_viewpoint`, `dog_patrol_circuit`, and `dog_passage`. The [lock](lock.json) lists each original source and model hash. The existing repository's [third-party notices](../../THIRD_PARTY.md) describe the upstream MIT controller/runtime and BSD-3-Clause Unitree geometry. The numerical-only check verifies every listed analysis source and saved data hash. Native execution additionally requires and verifies the external assets.

The primary scorer reproduces two effects, a 23.44-percentage-point improvement in two-time accuracy over keeping the old answer and a 5.43-second saving over refreshing whenever a relevant channel is invalidated. The independent audit checks 512 native missions and 1,050 lift legs. An openly signalled operation is part of the authored facility. The historical logs and comparisons describe the scope of that assumption. [Full study results](REPORT.md)
