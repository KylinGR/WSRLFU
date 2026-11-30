# Reproduce the registered indoor revisit measurements

From the project root, run the following command to verify aggregate visit counts offline. No third-party packages or recordings are required.

```sh
python3 reproduce_registered.py --summary-only
```

To rebuild the study from the researchers' original public files, create a Python environment with NumPy, SciPy, OpenCV, matplotlib, and a system curl installation. Our tested versions are NumPy 1.26.4, SciPy 1.15.3, OpenCV 4.10.0, and matplotlib 3.10.9. The study code pipelines multiple small public source requests; no account is required.

```sh
python3 reproduce_registered.py --cache ./registered-laser-cache --workers 32
```

The program fetches a fixed author-released ground-truth ZIP plus roughly 1.14 GB of sparse laser-containing compressed source chunks and additional RealSense chunks for the two diagnostic cases. Native ranges, depth pixels, coordinates, query decisions and spatial diagrams are generated locally below the chosen cache. Raw sensor downloads are temporary in memory except for selected laser evidence in the user's local cache. An interrupted run resumes from existing complete chunks. A clean run on a stable network with many parallel requests takes several minutes. Fewer workers trade throughput for lower concurrency. Add `--skip-depth-figure` to skip the optional independent depth check and metric diagram. The remaining twelve-way visit counts, 479 legal choices, physical sensor outcomes and historical-model certificates still run.

The software checks the original pose ZIP and twelve deterministic scientific output digests. The expected summary is 479 eligible/1,050 heldout registered work orders on 9/12 revisits, 211 matched plus ten contradicted old statements, and 209 matched/one contradicted after model-based checkpoint selection. Compared with 13,060 full-history logical lookups, the shared certificate requires 7,890 for the identical 479 first choices. Different hardware or math libraries can change final floating-point formatting; if a digest fails, compare the explicitly reported mismatch before interpreting it as a scientific discrepancy.

Original data and access terms are documented in studies/registered_ray_patrol/SOURCES.md. The release contains first-party analysis code and visit-level aggregate statistics. Source data and detailed per-scan or per-query derived tables are generated from the data authors' release. The public figure is regenerated on demand from personally downloaded source bytes and contains our own locally constructed relative metric diagrams.

## Common optima and the registered tie rule

The normal source reconstruction also appends the post-hoc analyses in studies/registered_ray_patrol/WEAK_OPTIMALITY.md. To recompute the two optimum definitions and associated clock-restricted analyses from a previously downloaded original scan cache without overwriting earlier scientific outputs, run the following.

```sh
python3 reproduce_registered.py --weak-from-cache --cache ./registered-laser-cache
```

This rebuilds the 479 heldout menus and K=16 model, verifies four original input digests, tests the two decision rules independently, and writes weak_reproduction.json in the cache. The full shared model has a common weak maximizer on 460 jobs and a fixed tie-broken output on 444. The original twelve scientific-output digests are in expected.json; the three post-hoc digests are in weak_expected.json.

The clock sensitivity separately retains 381 tickets after all recorded calibration end timestamps and 98 earlier tickets. Authors randomized released timestamp origins. A conservative within-scene refit retains 100 structurally unmodeled tickets. See WEAK_OPTIMALITY.md for complete denominators.
