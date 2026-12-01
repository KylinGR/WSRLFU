# Reproduce the single natural-return case

Run `python verify.py` for the offline check. This uses Python's standard library, derived integer hit/through counts, registered poses and source hashes. The program verifies the frozen protocol, the three-source screen, the primary and adjacent-sweep sensitivity counts, and both recovery denominators. No raw third-party sensors are contained in the numerical archive.

A native rebuild needs Python 3.10, NumPy, SciPy, h5py with LZF, Pillow, Matplotlib and ouster-sdk 0.11.1. The companion field_acquisition/observe.py and field_acquisition/range_file.py provide the geometry extractor and range reader. The workspace also has the identical reader in field_visibility. To restore the three small public pose HDF5 files without replacing the frozen registry, run these commands from this directory:

```sh
python -c "import json,registry as r; expected=json.loads((r.P/'registry.json').read_text()); assert all(r.sample(s)['sha256']==expected[s]['sha256'] for s in r.NAMES)"
OPENBLAS_NUM_THREADS=1 python fetch_native.py
OPENBLAS_NUM_THREADS=1 python analyze.py
OPENBLAS_NUM_THREADS=1 python fetch_by_start_sensitivity.py
OPENBLAS_NUM_THREADS=1 python analyze.py --start-sensitivity
OPENBLAS_NUM_THREADS=1 python support_planes.py
python verify.py
```

The native extractor addresses the [official M3ED S3 sequence directory](https://m3ed.io/sequences/#indoor), uses HTTP byte ranges rather than downloading the 33 GB recording in full, and stores source inputs under source/. The primary raw manifest includes the upstream ETag, selected scan and camera indices, timestamps, and SHA-256 hashes. The source imagery is available from the original provider under its terms. This package contains the measured count tables and retrieval code. M3ED by Chaney et al. is available under CC BY-SA 4.0.

The original scene-selection code intentionally refuses to overwrite its freeze. To repeat the pose-only preselection use registry.py in a fresh independent copy after moving aside that copy's freeze.json. Its registered event indices and hashes must match; a new machine's freeze timestamp will differ.
