# Leaving the report open on the same dormant HSR trace

A dormant target can stay inactive and answer “unknown” whenever its current location has no witness. On the saved HSR trace this single reporting change removed **six same-day contradicted “gone” claims**, left **25 additional absence claims unadjudicated**, and preserved exactly the **same 30 dated positive reports**. It changed 31 output fields and no other trace value. The number of explicit unknown reports rose from nine to forty.

The frozen common prefix included 88 eligible historical origins across 11 cohort windows. It issued 88 nominal first requests pooled into 38 purchased surface bundles. The common shared prefix missed 35 targets across 34 room/name combinations. Two follow-up visits each gave 70 matched requests and 69 distinct later room/name/date combinations. Thirty-seven requests had an exhaustive same-date name witness and 33 had none in the recorded searchable surfaces. These are overlapping observational dispatches. [Original HSR memory study](../hsr_semantic_memory/REPORT.md) · [Original robot data, Edith Langer, TU Wien](https://doi.org/10.48436/y3ggy-hxp10)

| Policy on 70 matched future requests | Current | Gone contradicted / unadjudicated | Unknown, current name observable / unwitnessed | Future pooled support bundles | Nominal requests by all names | Compressed bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original dormant output | 30 | 6 / 25 | 1 / 8 | 89 | 172 | 604,672,801 |
| Dormant, report unknown without a receipt | 30 | 0 / 0 | 7 / 33 | 89 | 172 | 604,672,801 |
| Proactive pending, two-look cap | 30 | 0 / 0 | 7 / 33 | 115 | 256 | 749,514,758 |
| Fresh search on each date, two-look cap | 31 | 0 / 0 | 6 / 33 | 114 | 251 | 749,041,145 |

The 30 positive reports represent 29 distinct later room/name/date combinations. The dormant policy acquired 25 of the 30 receipts from supports opened by peer requests; 23 receipts arrived while the target was still inactive. That distinction between a peer purchase and revival matters. Every support purchased by every peer, including purchases for prefix-positive names, is included in the cost. Removing a semantic assertion required no change to those purchases or the reactive state. The proactive reader signed exactly the same 30 requests. The fresh reader signed all 30 plus one further dated request at a cost of 25 additional pooled acquisitions versus dormant. An unwitnessed room/date is insufficient to establish a physical absence.

The diagnostic was proposed after the original trace results and prior discussion of relabeling were available. The code compares every original and changed leaf field, the complete trajectory with output fields removed, all opened support IDs, and all exact positive-request IDs. It verifies the original counts against the separately published aggregate. The input is the annotation-assisted frozen H2/shared/2 replay. The new blind visual-reader experiment uses a different evidence interface. The trace contains no trial of a new physical action on the HSR. [Aggregate counters and hashes](results.json) · [Pre-audit specification](PROTOCOL.md)

To reproduce, regenerate traces.json.gz using the original v7.1 memory study and compare the new aggregate from the project root. Raw names and per-ticket dates need not be redistributed.

```sh
python3 studies/hsr_dormant_output/audit.py studies/hsr_semantic_memory/traces.json.gz studies/hsr_semantic_memory/public_summary.json /tmp/hsr_dormant_output.json
cmp studies/hsr_dormant_output/results.json /tmp/hsr_dormant_output.json
```
