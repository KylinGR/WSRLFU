# Route choices on measured indoor topology

The projected-state solver and the context-aware two-branch compiler agreed on all 2,808 proof minima across 702 menu cases in 89 eligible buildings. The full visited-set reference completed 218 cases and agreed on all 872 proof minima under each of the two selectors. The other 484 searches reached the 12,000-state cap. No searches reached the wall-clock limit.

| Graph | Menu cases | Full-mask completed | Full-mask capped | Projected completed | Median projected time | Median branch time |
|---|---:|---:|---:|---:|---:|---:|
| 10 vertices | 178 | 178 | 0 | 178 | 0.69 ms | 0.49 ms |
| 16 vertices | 174 | 34 | 140 | 174 | 1.40 ms | 0.78 ms |
| 24 vertices | 172 | 2 | 170 | 172 | 2.52 ms | 1.20 ms |
| Complete component | 178 | 4 | 174 | 178 | 13.94 ms | 5.28 ms |

All 90 official scans entered graph construction. One largest component had fewer than nine eligible sites, and eight size-prefix instances would duplicate or exceed their component. The 89 complete components used for comparison had 11–345 vertices (median 102) and 12–737 edges (median 198). The remaining cases are induced subgraphs, nested inside the same buildings. The largest projected search retained 43,712 states. With k tracked sites, the exact search admits at most |V|·2^k states and takes O((|V|+|E|)·2^k log(|V|·2^k)) time under binary-heap Dijkstra, plus evaluating the fixed four-item selector. Here k equals six or seven. Unregistered context variables or visit-order dependence invalidate this state reduction. The experiment checks correctness for a finite family of deterministic selectors with known observation dependencies. Run times are descriptive single-process Python 3.10 measurements on an Intel Xeon Gold 5220.

Across the 534 complete-component budget cells, 325 permitted some route to emit the artificial unsafe proof. Applying fixed-priority routing after a context-dependent rank reversal falsely cleared 159 of them. With distinct proof requirements the count was 5/171. With deliberately overlapping requirements, the count was 154/154. The conservative individual-proof reachability envelope missed zero unsafe cells and blocked 37/209 actually safe cells. Across all 2,106 budget cells the static shortcut falsely cleared 644/1,267 unsafe cells and blocked 2/839 safe cells. The envelope had zero false clears and blocked 157/839 safe cells. The injected overlap, switch, menus, cost model and budgets sharply constrain the interpretation. These nested budget cells do not estimate how often a deployed robot errs.

## Reproduce

Use the official Git checkout and data under the provider’s applicable terms. From this study directory, the commands below regenerate derived results into a fresh location. The Python scripts require only the standard library and the historical `compiler.py` from `studies/route_witness_audit`. If the files have been relocated, pass its path with `--historical-compiler`. The runner verifies all 91 source files against the pinned revision and checks the protocol hash before evaluation. Elapsed times depend on the host. [Official source and licensing distinction](https://github.com/peteanderson80/Matterport3DSimulator/tree/589d091b111333f9e9f9d6cfd021b2eb68435925#license) · [Connectivity schema](https://github.com/peteanderson80/Matterport3DSimulator/blob/589d091b111333f9e9f9d6cfd021b2eb68435925/connectivity/README.md) · [Anderson et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Anderson_Vision-and-Language_Navigation_Interpreting_CVPR_2018_paper.html)

```sh
git clone --filter=blob:none --no-checkout https://github.com/peteanderson80/Matterport3DSimulator.git /tmp/r16-matterport
git -C /tmp/r16-matterport sparse-checkout init --cone
git -C /tmp/r16-matterport sparse-checkout set connectivity
git -C /tmp/r16-matterport checkout --detach 589d091b111333f9e9f9d6cfd021b2eb68435925
python3 benchmark.py --source /tmp/r16-matterport --output /tmp/r16-derived
python3 summarize.py /tmp/r16-derived
```

`rows.jsonl` contains derived measurements and clipped proof-minimum costs. A null cost inside a completed solver's list means unattainable under the highest budget. A null list means the solver returned unknown. `summary.json` contains per-scale and per-menu denominators, state counts and timing ranges. `run.json` records input verification and the registered exclusions. Timings in rows include both the fixed and contextual selectors for each Dijkstra search, and one selector for each terminal-routing method. Distances and health labels are experimental inputs. The source graph records, viewpoint IDs, coordinates and routes are available only through the provider.
