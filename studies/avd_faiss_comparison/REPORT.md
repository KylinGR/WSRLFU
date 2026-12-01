# Standard FAISS PQ/ADC against the recorded-view action guarantee

The author release contains 14 training scans in 12 physical homes. Homes 004 and 014 each contribute two scans. Calibration excludes the query scan; a sibling scan of the same training home may supply a template. Both held-out test homes are disjoint from all training homes. The historical protocol uses “home” for the author’s full scan ID. See the companion [source split audit](../avd_learned_search/SPLIT.md).

We used the official CPU FAISS 1.12.0 ProductQuantizer to fit a deterministic sample of 12,288 actual unaugmented Faster R-CNN crop representations from 14 training scans in 12 homes. All 600 official held-out-home dispatches, training thresholds, previous support templates, local movement and scoring were retained from the companion `avd_learned_search` experiment.

| Method | Changed direct trajectories/reports | Correct / signed under direct | Cold bytes for exact trajectories | Cold originals read | Shared bytes given preinstalled codebooks |
|---|---:|---:|---:|---:|---:|
| Full | 0 | 137 / 152 | 50,041,050 | 6,750 | 237,365 |
| Scalar2 | 151 | 147 / 150 | 37,782,705 | 4,525 | 257,331 |
| Scalar4 | 3 | 137 / 152 | 16,954,264 | 1,288 | 265,186 |
| Scalar8 | 0 | 137 / 152 | 14,353,208 | 29 | 148,511 |
| PQ64x8 | 241 | 124 / 125 | 40,271,868 | 5,256 | 243,541 |
| PQ512x8 | 132 | 143 / 146 | 34,650,358 | 4,088 | 257,877 |
| PQ1024x8 | 27 | 137 / 150 | 17,634,148 | 1,329 | 266,832 |
| PQ2048x8 | 1 | 137 / 152 | 15,976,004 | 173 | 240,394 |

These are 600-job results at the training F1 threshold. The direct PQ512 actor finds more correct boxes than full precision while changing 132 trajectories or reports. The exact refinement variants at each precision match all full paid views and boxes at both fitted cutoffs. Each certified variant includes truly losslessly packed native-width metadata and independently charged original refinements. PQ2048x8 is the coordinatewise learned-scalar limit. All PQ dictionaries contain 2,097,152 bytes of float32 centroids, costing a further 1.86–1.91 decimal MB for an initial installation. A recoverable archive must also retain its fine originals, even when the robot does not receive them. See `results.json` for all per-role cold and shared charges, native and packed dictionary sizes, total archive storage, permanent deletion and strict cutoff losses.

On the same 200 original fixed jobs, single-core full-precision matrix-vector scoring and movement took 45.9 ms per batch, versus 572.9 ms for the eight-bit certified scalar actor. Certified FAISS ranged from 853.2 to 1,393.4 ms per batch and an independent native C++ direct IndexPQ scan ranged from 323.1 to 738.3 ms. The full raw tensors and summaries were resident on this host. Network, camera, encoder and physical motion time are outside these measurements. The 200-job first-use traces include 18,149,850 full bytes/200 application requests versus 5,180,955 eight-bit scalar bytes/206 application requests from the same routes. Shared execution of these 200 encounters only two target names (23 eligible templates). The full 600 jobs encounter three names (32 eligible templates).

All seven codecs enclose the original similarity on all 48,669 candidate/template pairs across 4,308 legal scene/target candidate rows. FAISS native IndexPQ.search and the independently indexed official FAISS inner-product table produce identical tier decisions and all native 600-job actions at both cutoffs for every PQ size. We validated the exact trajectory and report output on 19,200 full/certified method-job comparisons (method contrasts reuse the same 600 jobs). Bounds follow the signed dot-product support calculation, while observed task outcomes and timings are empirical.
