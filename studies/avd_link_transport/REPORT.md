# Live archive reads under controlled bandwidth and per-request delay

The client inherits the original closed-loop search thresholds from 14 training scans in 12 physical homes. Calibration excludes the query scan and can use a second scan in homes 004 and 014. Neither test home occurs in training. See the companion [source split audit](../avd_learned_search/SPLIT.md).

We ran the eight-bit action-first actor and the full reader against a real TCP archive. The fixed sample comprises 20 equally spaced exploration tasks and 20 approach tasks from the host timing subset. Each stream purchased 428 source camera views under the frozen training-F1 operating point. All 1,920 timed method/job comparisons reproduced the complete original full-reader trajectory and signed box. The archive process independently read the actual losslessly packed source features and server responses contained those bytes.

| Link profile | Cold full (s) | Cold selective (s) | Shared full (s) | Shared selective (s) |
|---|---:|---:|---:|---:|
| Unshaped loopback | 0.053 | 0.208 | 0.021 | 0.132 |
| 8 Mbit/s, 8 ms reply | 4.126 | 2.026 | 0.229 | 0.283 |
| 100 Mbit/s, 8 ms reply | 0.772 | 0.978 | 0.065 | 0.208 |
| 100 Mbit/s, 50 ms reply | 2.457 | 2.876 | 0.156 | 0.440 |

Times are median seconds for the complete 40-job stream. Each of four profiles, two cache settings and two methods has three timed repetitions, yielding 48 streams. Cold dispatch transfers are 3,629,970 payload bytes in 40 requests for full precision and 1,049,508 in 43 requests for selective reads. Keeping the archive records across all 40 tasks reduces the full reader to two requests and 170,513 payload bytes. The selective reader needs five requests and 70,357 bytes. The two task cohorts request two identities in this 40-job subset.

At 8 Mbit/s with 8 ms server delay, the cold selective actor saved 2.102, 2.099 and 2.100 seconds in the three paired repetitions. Across all seven remaining conditions the full reader was faster in each pair. The extra local work and round trips remain when a shared small gallery can be fetched in two messages. This run measures actual matching, request/response framing, feature decoding, decisions and updates on a controlled loopback transport. No physical Wi-Fi performance, battery use, sensor capture, or locomotion time was measured.

The original implementation pinned only the client and allowed subsequent server processes to inherit that affinity. We replaced those timings with the complete corrected run. Client logical CPU 10 (package 0/core 11) and server logical CPU 11 (package 1/core 11) are distinct physical cores. Every server reported its singleton mask at startup and the client checked its singleton mask on both sides of every timed stream. The independent audit reconstructed the source payload hash, contents, application-frame bytes, call count and route outputs. The observed median and each paired difference appear in `verification.json`; all 48 measured streams are in `results.json`.
