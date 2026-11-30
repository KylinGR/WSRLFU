# A true answer can change to a false citation when the robot looks again

In one ARKitScenes visit, the independent reference shows a chair in frames A and C and verifies its absence in B. Asked to show a frame without a chair, a writer with access to AB cited B correctly. Once it also saw C, its learned cross-view ranking chose A. The underlying existential answer was still true because B still existed. The new citation was factually wrong about its own frame. Neither A's pixels nor its local eligibility changed. This happened at every registered grade from 0 to 926. A second visit exhibited the converse frame swap, with references absent/present/absent and a bad switch from A to B through grade 967. Both examples can be regenerated from released numerical receipts. [Both examples](examples.json)

The fitted writer uses actual detector and image-observer grades from the ordered RGB frames. It predicts whether each candidate observation licenses the requested local proof and uses the estimated probability to rank eligible photos. It was trained on 700 disjoint first recordings. We reused 378 previously designated calibration and 379 evaluation second recordings. The visit-level outcomes of earlier work were known when this secondary analysis was designed. The graph for the visual comparison is a research-defined line where AB is the compulsory prefix and ABC requires an extra excursion before delivery. The recordings are handheld, and only the three actual exposures are replayed. [Protocol](PROTOCOL.md) · [Apple ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes)

| Across all 1,001 levels | Calibration (378 visits, 2,268 queries) | Evaluation (379 visits, 2,274 queries) |
|---|---:|---:|
| Visits where a feasible citation was omitted by the closure check | 95 | 109 |
| Distinct affected visit/query pairs | 101 | 113 |
| Visits with an omitted, genuinely unlicensed citation | 0 | 2 |
| Distinct visits on which any-level family risk was understated | 0 | 1 |
| Visits with understating of the last unsafe level | 0 | 1 |
| Visits with any omitted positive localization citation | 0 | 0 |
| Visits with any omission after anchoring context to mandatory views and the candidate itself | 0 | 0 |

The contextual evaluation incidence was 109/379 (28.76%, visit-level Wilson interval 24.43–33.51%). Each of the 113 affected queries asked for a frame supporting absence, distributed over chair/sofa/toilet as 24/15/74. At grade 950, 82 visit/query pairs had a feasible omitted citation and the family audit registered 48 unsafe visits versus 49 under exact enumeration. The fixed-order repair used the same 35 learned coefficients and source data. It retained multi-view information available on every legal route; only the information permitted to rank each source changed. The fitted local-only and original fixed-priority controls also had zero omissions on both partitions. A separate integer-level walk implementation agreed on every selected witness and minimum cost. The original fixed tree shortcut could only omit feasible citations on this line; the shortcut that freezes a priority in an arbitrary cyclic graph can err in either direction.

A separate capability check passed only the allowed images to each scorer and denied all reference annotations. The tested dispatch rule used full enumeration for the context-dependent writer, even on visits where no violation was observed. It used the closure shortcut for writers whose score-input interface guarantees a fixed ranking. The resulting sets matched direct enumeration across all 8,950 contextual and 26,850 fixed-priority evaluation query/cutoff bands. This is a structural software check added after the primary analysis. [Capability-limited implementation](safe_audit.py) · [Complete counts](access_check.json)

### What changed at the calibrated operating point?

The two contextual auditors independently returned cutoff 976. At that cutoff their family counts and issued replies were identical. With both permitted terminal histories, 28/379 evaluation visits had an unlicensed report (7.39%). All four writers exceeded the descriptive 18/379 target. These are observed results on reused recordings. A batch rank’s probabilistic statement is over the original random partition under its assumptions; calibrating a secondary writer on a partition whose earlier outcomes were already known cannot be treated as a fresh blind guarantee.

| Writer | Cutoff | Visits with any bad issued report | Supported at ABC / 2,274 | Wrong cited sign | Indeterminate source | Withheld |
|---|---:|---:|---:|---:|---:|---:|
| Contextual rank, either exact or shortcut calibration | 976 | 28 | 793 | 13 | 11 | 1,457 |
| Same weights, anchored context | 980 | 21 | 746 | 9 | 7 | 1,512 |
| Local-only fit | 976 | 28 | 792 | 13 | 12 | 1,457 |
| Original local-grade rule | 976 | 26 | 793 | 13 | 11 | 1,457 |

No positive localization errors occurred at these calibrated cutoffs. Across all grades the contextual writer showed no increase in positive-witness omissions. The two contextual auditors yielded the same calibrated service, and the local-grade baseline matched its supported count. Anchoring can change calibration and service even if it restores exactness of the shortcut. The value established here is an auditable boundary on what the robot can cite. Outcomes at the original 950 operating grade, including the single family error the shortcut missed there, are a preregistered sensitivity and remain separate from the new calibrated operating point. [All grades and writers](results_complete.json)

### What is feasible on actual buildings?

We processed all 90 Matterport3D Simulator connectivity files at a fixed official revision. A registered minimum of nine distinct sites left 89 full components with 11–345 vertices and up to 737 edges. A cross-checked exact solver remembered the current vertex and only the six or seven observations the constructed writer could use. At the largest map sizes, all 178 complete-component menu cases finished. An unrestricted solver storing every visited vertex finished 4/178 before the 12,000-label ceiling. Across all graph sizes and menus, the two context-aware solvers agreed on 2,808/2,808 proof minima; the unrestricted solver agreed on all 872 contextual minima in the 218 cases it completed. The other 484 runs hit the label cap, with zero wall-clock timeouts. On the full components, median times were 13.94 ms for projected search and 5.28 ms for separate marker-conditioned routing on the registered host.

With distinct candidate requirements, treating a context-dependent preference as permanent falsely cleared 5/171 unsafe full-component budget cells. With identical prerequisite locations for the first two competing proofs, it falsely cleared 154/154. A conservative rule that kept every individually reachable candidate missed no unsafe cases and unnecessarily withheld in 37/209 safe cells. Graph geometry comes from measured physical viewpoints; budgets, proof menus, the marker causing the rank reversal and the identity designated unsafe are controlled probes. These frequencies do not estimate real perceptual risk. [Topology protocol and per-scale results](topology/README.md) · [Anderson et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Anderson_Vision-and-Language_Navigation_Interpreting_CVPR_2018_paper.html)

### Analysis record

The main protocol and model code were hashed before training, the fitted models before second-recording analysis, and the first evaluator before computing results. On reading the first report we found that its score threshold counts represented unsafe publication at the cutoff *or any more cautious level*. We retained those values and added separate counts for actual publication precisely at the cutoff. The model, experiment, stopping criteria, original result arrays, and thresholds stayed identical. The final file distinguishes both metrics. The two worked examples are an exhaustive descriptive lookup of the implicated rows. No experimental source imagery, annotations or scene graphs are included in this supplement.
