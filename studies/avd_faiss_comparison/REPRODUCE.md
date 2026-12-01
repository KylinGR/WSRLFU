# Reproduce the native product-quantization comparison

The training archive has 14 scan IDs from 12 physical homes. The inherited calibration excludes the current scan, permitting a sibling scan in homes 004 and 014. The two evaluation homes are entirely held out. The split and source test for the recorded operating rules appear in the companion [source split audit](../avd_learned_search/SPLIT.md).

Use Linux, GNU tar, Git, Python 3.10, and an isolated environment. The reference run used x86-64 AVX-512 CPU FAISS and NumPy 1.26.4.

```sh
python3 -m venv /tmp/wsrlfu-faiss-venv
/tmp/wsrlfu-faiss-venv/bin/pip install 'numpy==1.26.4' 'faiss-cpu==1.12.0'
/tmp/wsrlfu-faiss-venv/bin/python studies/avd_faiss_comparison/reproduce.py --work /tmp/wsrlfu-avd-pq
```

Use an empty work directory. The command finds or retrieves the pinned 6.36 GB official author archive, prepares the training/test interfaces and their 600 original search reference routes through the companion `avd_learned_search` entry point. It re-extracts the hash-selected 12,288 training-only unaugmented crop features, checks the matrix shape and provenance, refits each official PQ codebook, seals all method-specific acquisitions before scoring, verifies every legal test candidate/old-template interval, then reconstructs actual first-use packet payloads and measures all policy variants. `results.json`, `verification.json` and the aggregate `packet_summary.json` are checked against the versioned release. Fixed reference fingerprints use the original software build. Floating point kernels from a different FAISS build can change fine-grained fingerprints. Wall-clock times are remeasured on the current machine.

To reuse an official download, source comparator and already completed companion reference pass `--archive /data/ActiveVisionDataset.tar.gz --repo /data/RL_for_AVOS --prior /data/avd-search`. The prior must contain the official member index, isolated test interfaces and labels, prepared training/features, the frozen calibration and sealed reference trajectories. Use `--cpu ID` to select one available online timing core or `--skip-timing` to verify only outcomes and traffic. The source host fitted four families concurrently, two cores per family; the offline timing record includes relevant CPU affinities. The default range download uses a second archive's worth of temporary disk space as retrieved chunks.

`timing.json` contains 30 primary variants, six hundred job timings per variant, per-repeat totals and pooled per-job percentiles. `timing_native.json` contains the separate native end-to-end FAISS C++ direct scans and full control. `offline_times.json` contains measured local fit and simultaneous startup costs. `packets.py` can independently regenerate both cache schedules on exactly the first 100 original exploration jobs and first 100 original approach jobs (indices 0–99 and 400–499). In its chosen output directory, `<method>-<state>.json.gz` has ordered acquired-frame requests, each with one or more replies identified by byte length, raw source record ID, and SHA-256. `blobs/<sha256>` is the actual framed raw-or-zlib payload. These author-derived records are regenerated locally and excluded from distribution. The optional PQ dictionary is preinstalled in the packet traces. The release includes only aggregate payload counts.

The comparison uses the published [FAISS library](https://arxiv.org/abs/2401.08281) and [official ProductQuantizer interface](https://faiss.ai/cpp_api/struct/structfaiss_1_1ProductQuantizer.html). The original AVD source is linked in the companion provenance notes.
