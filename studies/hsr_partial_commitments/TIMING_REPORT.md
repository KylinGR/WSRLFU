# End-to-end host timing for fieldwise commitments

Six counterbalanced paired measurements per window reached the exact same conclusions and scan grants as the pre-existing frozen records. Each run starts a fresh native point-cloud proposal cache and a fresh scoring cache on the same one-thread host. We charged the wall and process CPU time for every paid uncompressed file read and hash, native point parsing and geometric segmentation, semantic matching, acquisition decisions and memory writes. Raw archive download, precomputed historical dispatch and gallery fitting, and post-seal scoring remain outside the timer. [Registered timing protocol](TIMING_PROTOCOL.md) · [Raw timings and host environment](timing_raw.json)

| All three dates in all 11 windows | Two-bit all-or-nothing | Two-bit fieldwise | Fieldwise minus all-or-nothing |
|---|---:|---:|---:|
| Native point-cloud reads | 157 | 154 | −3 |
| Actual uncompressed PCD bytes read | 1,367,955,996 | 1,352,450,397 | −15,505,599 |
| Source ZIP compressed byte equivalents | 1,066,312,768 | 1,053,951,080 | −12,361,688 |
| Wall time, sum of paired window medians | 19.579 s | 18.998 s | −0.581 s |
| CPU time, sum of paired window medians | 19.575 s | 18.991 s | −0.584 s |

The wall-time difference amounts to 2.97% of the all-or-nothing sum. The prespecified paired window bootstrap 95% intervals were [−1.417, −0.073] s (wall) and [−1.418, −0.078] s (CPU). Eleven windows share rooms and dates. These intervals describe timing variation in this host replay. By room, wall-time differences were −0.406 s (BigRoom), −0.077 s (Kitchen), −0.079 s (LivingArea), −0.024 s (Office) and +0.005 s (SmallRoom). The six whole-corpus wall differences were −0.088, −0.547, +0.600, −0.785, −0.223 and −0.329 s. Five repetitions favored fieldwise. Individual machine runs varied in both directions. [Window/room/repetition summaries](timing_results.json)

The Intel Xeon Gold 5220 has a reported nominal 2.20 GHz. The single process was pinned to logical CPU 36 (sibling 0) on a shared 72-logical-CPU host. Linux 5.15.0-204, Python 3.10.12, NumPy 1.26.4 and SciPy 1.15.3 used one BLAS/OMP thread. All provider PCDs were read before timing to warm the OS file cache. Every arm/window still reopened the original files, recomputed their SHA-256 and segmented granted geometry. The 132 measured runs produced zero major page faults. Across the 66 within-window pairs the mean difference was +0.007 s with fieldwise first and −0.048 s with fieldwise second. Orders were exactly balanced by window, which limits the effect of the warm-order trend on the aggregate. The results include no measured physical motion, network transmission, cold-storage fetch, robot processor latency or energy consumption. [Independent design/interval verification](timing_verification.json) · [Native-byte verification](timing_native_bytes.json)
