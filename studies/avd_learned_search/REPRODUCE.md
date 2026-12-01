# Reproduce the recorded-view search

The calibration gallery excludes the current scan. It may include a different scan of the same home for homes 004 and 014. The two evaluation homes are excluded throughout fitting. See [the original split and calibration audit](SPLIT.md).

From the repository root run on Linux with Python 3.10, NumPy 1.26.4, GNU tar and Git:

```sh
python3 studies/avd_learned_search/reproduce.py --work /tmp/avd-search-new
```

Select an empty output directory. The program downloads the official author archive and comparator under the chosen cache, checks the original 6,364,850,522-byte file's SHA-256, extracts its original graph and proposal annotations, selects the needed original embeddings, fits only on the 14 training scans from 12 homes, acquires the policies' routes, scores them, removes non-granted historical blobs for six eight-bit reruns, reconstructs semantic witnesses, and compares all four output JSON files with the release. Source images and embeddings are obtained under the author's terms. The repository distributes no original image, feature, or private packet payload.

To reuse an authorized local source archive and pinned author checkout pass `--archive /data/ActiveVisionDataset.tar.gz --repo /data/RL_for_AVOS`. Use `--native /data/avd-source` for the original source JSON extraction created by `studies/mobile_interventional_sources/acquire.py`. A previously prepared search input can be supplied with `--prior /data/avd-search`; calibration and all requested actions are still recomputed. The raw archive and the original published test files are checked. Running without those cache hints rebuilds everything. See [the authors' official release](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b).

The reusable stages are `prepare.py`, `optics.py`, `search.py`, `score.py`, `audit.py`, `tiers.py`, and `check_witness.py`, in order. `PROTOCOL.md`, `SCORING.md`, and `TIERS.md` document the original observation boundary and timing of extensions. The full source archive takes 6.36 decimal GB; the optional range-download cache temporarily stores a further copy as retrieval chunks.
