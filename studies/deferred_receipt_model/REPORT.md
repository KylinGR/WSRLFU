# Which model entries does a patrol robot need before it moves?

A patrol receives a request for a signed cargo identity. It can take a lateral view before choosing an upstairs or downstairs source. Four historical model entries describe the two eligible camera sources' readout performance on the two cargoes. Their individual decoder losses are allowed to range from 0 to the 90-second cost of an unfilled signature. The robot may ask for any entry at planning time. An entry never discloses which cargo arrived. The cargo field stays empty until a qualifying terminal photograph is acquired.

On the original 18-layout Go2 calibration panel, with the previously used 7/8 dispatch prior for the drum, the robot can prove that it should buy the side view after opening **one of the four** entries: the upstairs reader for the more probable cargo. All completions of the other three entries support that first action. On an open side view it waits upstairs without asking for another entry. On a closed side view it opens only the downstairs entry for the more probable cargo before descending. Neither model entry for the less probable cargo is needed anywhere on this patrol. Its actual identity can nevertheless be signed when acquired.

## Native model and exact root comparison

The 432 calibration tracks contain 72 eligible downstairs and 18 eligible upstairs cargo captures per class, counted as trajectory rows. The source-eligibility and early-observation laws and motion times were identical across paired classes on this panel. The sparse planner and its comparators all receive that class-blind opportunity graph, the same known cargo masses and the same model interface. A lookup reveals one empirical conditional decoder statistic. The previous calibration table already contains its underlying labels, so this experiment measures model entries requested and computation, rather than person-hours of new annotation.

| Native model on the unchanged six routes | Minimum root rows at p=1/2 | Minimum root rows at p=7/8 |
|---|---:|---:|
| Factored exact DP given the entire per-class table | 4 consumed | 4 consumed |
| Independent lower/upper bound per root, over all query orderings | 4 | 3 |
| Paired source-usage bound with its automatic greedy ordering | 4 used | 2 used |
| Exact robust root with its automatic occupancy ordering | 4 used | 2 used |
| Exact robust root with three-knot regret-based query ordering | 2 used | 1 used |
| Exhaustive best retrospective support for the exact robust root | 2 | 1 |

The last row tests all 16 subsets of model entries and optimizes over every completion in the declared continuous box. Retrospective minimization cannot be used to pick a row before its reply is known. The implemented query rule independently attains these two minima. We introduced it after finding the four-row example, then froze it for the new prospective trajectories. The 7/8 regime remains certified even when the unknown upstairs minority model fails completely. If both majority rows have been read, the minimum open-view advantage over a competing root across the remaining continuous box is 2.174 seconds. Below a majority mass of approximately .82668 the same two-row pattern ceases to certify the side root. Changing the known prior from 7/8 to 1/2 forces the original occupancy-ordering solver to open both remaining minority rows. A four-second authored side-access surcharge also forces it to open them while retaining the side decision; an eight-second surcharge switches it to direct descent. These surcharges are hypothetical prices on the measured routes.

Independent chronological playback of all 144 signed dispatches in the earlier 36-layout online panel matched first action, continuation and actual answer in every instance. The sparse rule acquired the same 72 upstairs and 72 downstairs receipts as the original live controller; all 144 final RGB hashes and true source regions were verified, including the 72 less probable cargoes. Average time after the front decision was 46.328 simulated seconds. The 7/8 controller made 1.5 model lookups per cold job, one on open and two on closed. A shared model cache over the entire deployment would require two distinct lookups in total, as against four for eager initialization. This playback and the new online sample below are distinct.

## New prospective, genuinely online simulation

After the model-query policy and the earlier replay were complete, 24 independently sampled, previously unassessed layouts (8 per lift height) were frozen. Each of 96 crossed two-wing/two-cargo physical worlds was integrated twice in MuJoCo from the initial pose. One controller invoked the robust model-query policy inside real-time front and side callbacks; the other purchased all model entries and ran exact factored DP during its own callbacks. No recorded motion branch was substituted for either newly integrated robot.

| Held-out outcome | Deferred model | Complete model |
|---|---:|---:|
| Dispatches | 96 | 96 |
| Calibration rows read at the first action, sum | 96 | 384 |
| Further rows requested after 48 open side images | 0 | 0 |
| Further rows requested after 48 closed side images | 48 | 0 |
| Rows per cold dispatch over the whole mission | 1.5 | 4 |
| Jobs with neither rare-class model row ever requested | 96 | 0 |
| Valid final identities, including rare cargo | 96/96, including 48/48 rare | 96/96, including 48/48 rare |
| Unsupported or incorrect receipts / mechanical failures | 0 / 0 | 0 / 0 |
| Elapsed time after initial route decision | 46.4125 simulated seconds | 46.4125 simulated seconds |

All 96 pairs matched in first action, continuation, full motor/carriage arrays, actual time, acquired RGB bytes and signed outcome. There were 768 audited acquired images across both controllers. Terminal identifiers were checked against their cited raw-pixel hashes and source geometry. At the fixed 7/8 prior the cargo values were cross-generated equally to test both classes; the rare class therefore accounts for 48 of the 96 actually executed worlds. None of the 24 layouts was discarded. Equal trajectories are the expected result when both solvers optimize the same decision model. Runtime of the external planning CPU and the internal simulation clock are distinct. This experiment establishes preserved execution and measured model-access savings on this apparatus.

## Multiple previews, a changed schedule and an exception

The composed grid has two or three sequential opportunities to buy previews. The lower return, upper read, pass and lateral motion prices originate from the same two-floor calibration. The third location, multi-stop transitions, observation probabilities, queue jump and source/identity couplings are designed conditions. They do not represent a continuously executed multi-stop Go2 route. The exhaustive grid comprises 96 settings crossing six design axes. The 2-identity uniform and head-heavy controls coincide because the head probability is .5 in both; these are repeated settings, not independent replications. The correct first action was to preview in 58, descend in 26 and leave the report unfilled in 12 settings. Optimal play used up to a second preview on 51 settings and up to a third on seven; the remaining 38 chose no preview.

| Model computation on 96 settings | Total historical model entries read | First action matches exact DP | Maximum regret |
|---|---:|---:|---:|
| All rows, aggregate once, then factored exact DP | 7,872 | 96/96 | 0 |
| Ready-made aggregate means and factored DP | 0 further entries | 96/96 | 0 |
| Ordinary lazy action intervals | 4,254 | 96/96 | 0 |
| Same ordinary stopping rule, paired query ranking | 4,266 | 96/96 | 0 |
| Paired occupancy bounds | 4,260 | 96/96 | 0 |
| Paired bounds plus exact root recourse, occupancy ordering | 4,248 | 96/96 | 0 |
| Three-knot robust query ordering and exact root recourse | 5,025 | 96/96 | 0 |

The query ordering that attained the smallest native certificate read more entries than ordinary lazy intervals on this wider grid. It used fewer on 23 settings, the same on 46, and more on 27. By catalog size (2/16/64), its total accesses were 86/875/4,064 against ordinary intervals' 96/789/3,369. Thus the empirical claim concerns certified omission and selective reopening, not a uniform improvement in query count or speed. In a constructed common-source case, canceling the identical unmodeled receipt cost needed zero reads, while ordinary intervals requested six of eight. All recorded grid results, including the neutral and unfavorable cases, are retained.

Adding an announced 12-second lower-level return delay after a preview changed the optimal first action in 14 of the 48 matched settings. Rechecking the old source entries against the new motion model needed no additional source queries on this particular grid. Following the old decision without rechecking could lose 2.157 equivalent seconds. A separate coupled-cue construction makes its observation distribution depend on which of two scanners can read the item. The correct model spends five seconds to acquire it and costs 29.5 instead of 65; the incorrectly pooled model skips it. Grouping only identical likelihood profiles reproduced the full conditional calculation after 120 opaque label permutations (largest discrepancy below 1.5e−14). No natural sensor independence is inferred from finite data outside the declared native apparatus.

## Validity and computation

The normal-form checker explicitly allows each completion to use a different best continuation. It reproduced 216 comparisons with maximum error 1.34e−15 and checked 108 issued full-box certificates. In a strict counterexample, the best root beats its rival by at least .05 throughout its uncertainty interval even though each fixed continuation can lose .20. Ordinary and paired single-witness rules must open the entry; the exact recourse certificate acts without opening it. In a second example with two adaptive roots, their differences at box vertices are −.20 and −.16, yet the first loses .05 at the midpoint. The restricted solver declines that case and a general policy LP finds the violation.

All methods share the same graph and reporting contract. The eager baseline uses a factored exact backward recursion and never enumerates product worlds. Its median native root compute time at the 7/8 prior was .068 ms including reading all four entries; with aggregates already supplied it was .034 ms. The same robust solver with its row cache full took 5.48 ms, and cold three-knot planning took 45.77 ms. On this machine a cold external model entry would have to cost about 15.2 ms for the 1-row root to break even against eager local lookups, assuming paid independent accesses and ignoring stationarity/cache reuse. At equal prior the corresponding threshold was 42.7 ms. For the 96-setting grid, full factored DP took roughly .2 ms, ordinary/paired roughly 20 ms, exact recourse roughly 62 ms, and the three-knot procedure roughly 3.05 s in a separate eight-worker run. Timings are machine/load dependent. These are planning times, not seconds of robot travel.

The uniform certificate licenses only the current action. It assumes any model entries needed for a later decision can then be retrieved and the graph can be reevaluated. The claim does not hold if future audits are unavailable or expire unnoticed. The implementation also requires an appropriate history/identity factorization, or a split into distinct likelihood profiles. A full belief planner supplied with exactly these capabilities can reproduce the policy. The empirical distinction is whether a model of reading a named cargo must be consulted before the robot moves or can remain open until a particular acquired view makes it matter.
