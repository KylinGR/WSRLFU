# Real mobile-robot image choices

Run `python reproduce_active.py` at the repository root using Python 3.10 with NumPy 1.26.4. The command refits the training distribution, replays the 2,784 original decisions and 8,037 paid reads, checks an independently exported digest of the native choices, verifies the supported/unsupported/deferred counts for every policy and home, and regenerates the two simultaneous bootstrap intervals. The small anonymous sufficient statistics contain symbolic perception outputs, validity flags, route lengths, and household/recording cluster numbers. The distribution of first actions and actual changes in endpoint are reconstructed. No original RGB, pixel mask, bounding box, absolute pose, timestamp, public or private home/recording identifier, source offsets, weight file or other real-world raw sensor output is part of the statistical data.

The [registered protocol](PROTOCOL.md) and [study results](REPORT.md) cover the two strong-comparator tests that failed, plus the one of 30 endpoint-switch pairs in which both changed assignments produced supported reports. [Checked comparison tables](expected_public.json) · [Source and benchmark attribution](SOURCES.md)

## Regenerate the native inputs separately

The original data are maintained by the University of Málaga MAPIR group. [Dataset project](https://mapir.isa.uma.es/robothome-dataset/) · [Zenodo release](https://zenodo.org/records/3901564). Use the existing repository's `studies/robot_home_rgb/source.py` to retrieve and validate the original labelled RGB-D plain-text archive. The source MD5 is `e562d4e494a5ac1c83ef0edd6a768f90`. Extract its gzip layer into a seekable tar file and assign that local file path to `SOURCE_TAR`. Use the original Torchvision Faster R-CNN ResNet-50 FPN v2 COCO weights. The native study lock includes their SHA-256 and the hash of the new geometry-only registration. The statistical replay above needs none of these external assets.

From `studies/active_vision_patrol` in a copy of the repository, the following commands reconstruct the omitted geometry, verify the original frozen source, rerun the detector on the development images, refit the policy, execute each held-out sensor/action sequence and independently audit the raw images and labels. The four original workers each read and infer one RGB at a time on their assigned GPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python geometry.py "$SOURCE_TAR" geometry.json
python freeze.py verify
python sensor.py train geometry.json "$SOURCE_TAR" training_records.jsonl --device cuda:0
python planner.py training_records.jsonl
python freeze.py verify
for j in 0 1 2 3; do
  python live.py "$SOURCE_TAR" --shard "$j" --shards 4 --device "cuda:$j" &
done
wait
python score.py "$SOURCE_TAR"
python audit.py "$SOURCE_TAR"
```

The near exposures come from a buffered multi-camera rig. The policy purchases them on request; source timestamps may differ by up to 150 ms. It never re-drives the source robot. The original source records, which readers retrieve separately, provide the independent motion and pixel audit. The hosted anonymous numbers support the policy and statistical replay and cannot reconstruct someone's home imagery.
