# Recompute the office imager audit locally

The source is the fixed OpenLORIS-Scene author release at revision `cbc03108723d08322b23d0338680bffa9404cce9`. The office trajectories use external optical localization. Both sensors and their projections still share the supplied robot poses, rigid calibration and geometric target selector. Three nearby Hokuyo sweeps produce a paid laser sign. Each D435i result uses independent authenticated ROS topic bytes. The authors' imaging header alias, millimetre scale and depth projection conventions are documented in `../registered_ray_patrol/SOURCES.md`. The original content is available at the [authors' fixed mirror](https://huggingface.co/datasets/shixuesong/openloris-scene/tree/cbc03108723d08322b23d0338680bffa9404cce9) and the [dataset site](https://lifelong-robotic-vision.github.io/dataset/scene.html).

From the research root, first reconstruct the older laser benchmark, the current station policies and the existing two-target depth diagnostic following `studies/registered_ray_patrol/REPRODUCE.md`. Point the following commands at its native cache (containing `truth.zip`, `sampling.json`, `indices/` and `chunks/`), supplying a second empty directory for new camera ranges. Scripts use Python 3, NumPy, SciPy, OpenCV and curl. The prior acquisition generated the source cache without persisting most original depth image bytes. This experiment refetches only camera-bearing chunks needed by the frozen tasks. Every acquired chunk, header and footer receives its own SHA-256 local record. Local raw source files, detailed scores and frame coordinates are kept on the research machine. Run the numerical audit after the scorer.

```
sha256sum -c studies/office_cross_sensor_policy/LOCK.sha256
python3 studies/office_cross_sensor_policy/acquire.py /path/to/laser-cache /path/to/camera-ranges
python3 studies/office_cross_sensor_policy/score.py
python3 studies/office_cross_sensor_policy/audit.py /path/to/laser-cache /path/to/camera-ranges
```

For an offline check after a completed initial acquisition, recompute `audit.py` directly from native cached compressed chunks even if all intermediate per-visit decoded JSON is removed from the second cache. To force a fresh from-native acquisition without repeating downloads, move the per-visit `office1-*.json` files out of the second cache and call `acquire.py` again. No controller receives a D435i evaluation result during station selection. All controls, trial durations, source denominators and unobservability handling are fixed in the dated protocol and policy-file lock.
