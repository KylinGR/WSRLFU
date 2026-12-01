# Reproduce the live TCP controlled-link run

The frozen cutoff and template catalog come from 14 training scans in 12 physical homes. Within training, calibration excludes the current scan and permits a sibling scan where present. All scans from both test homes are held out. See the companion [source split audit](../avd_learned_search/SPLIT.md).

The client and archive need Linux, two available logical CPUs, Python 3.10, NumPy 1.26.4 and the pinned FAISS 1.12.0 environment of the companion source study. All observed historical content is generated from the official Schmid AVD archive. The protocol and code freeze are recorded in `PROTOCOL.md` and `placement.sha256`.

First run `studies/avd_faiss_comparison/reproduce.py` following its `REPRODUCE.md`. A cold reconstruction with `--work /tmp/wsrlfu-avd-pq` generates the original AVD reference under `original`, the FAISS policy action traces under `pq`, and immutable first-use payloads under `packets`. If the FAISS run received `--prior`, use that original prepared directory in place of `/tmp/wsrlfu-avd-pq/original` below. The code reads these inputs and writes results to the output locations supplied on the command line.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/tmp/wsrlfu-faiss-venv/bin/python studies/avd_link_transport/live.py /tmp/wsrlfu-avd-pq/original /tmp/wsrlfu-avd-pq/pq /tmp/wsrlfu-avd-pq/packets /tmp/transport-measured.json
/tmp/wsrlfu-faiss-venv/bin/python studies/avd_link_transport/verify.py /tmp/wsrlfu-avd-pq/original /tmp/wsrlfu-avd-pq/pq /tmp/wsrlfu-avd-pq/packets /tmp/transport-measured.json /tmp/transport-audit.json
```

The client chooses two different cores from its initial allowed affinity mask, preferring distinct physical cores when Linux exposes package/core topology. To request two available IDs explicitly add `--client-cpu ID --server-cpu OTHER_ID` to `live.py`. Every archive is spawned as a new process and reports its actual affinity before the client connects. Bootstrapping the archive, preloading local current features, and establishing the socket precede the measured interval. The client starts each timed stream with an empty history cache. In the cold-per-job condition it clears the cache again at every job.

The verifier reconstructs each request with the independent original AVD scalar encoder, compares every newly retrieved payload to its source hash and original raw-or-zlib bytes, and checks every per-stream framed send/receive count against the reconstructed records. It checks the full Cartesian product of method, profile, cache and repetition, and verifies the complete 40 reference routes. Re-run times will vary according to host and operating system; the 40 catalog indices, all action comparisons, 428 views per stream, RPC counts and payload byte totals are deterministic. The release distributes only code and aggregate results. Study input features and server payloads are regenerated from the author's official archive.
