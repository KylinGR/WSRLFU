# What does a missed observation allow a mobile robot to conclude?

Three follow-ups use original OpenLORIS or ObChange recordings to test specific consequences of leaving a world fact unresolved. The patrol and tests in the earlier paper version have a persistent archive at the v7.0.1 tag. [Primary two-floor Go2 study](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v7.0.1) · [Versioned supplementary release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v7.1.0)

## Where was the object observed?

In 169 same-name revisits, the Toyota HSR's original above-floor surface annotations yielded 117 present locations. Expanding the admissible evidence to incidental floor labels in the same scans recovered eight of the remaining 52 names. Two of those eight had multiple incompatible candidate positions, so the evidence supported existence in the reconstruction while leaving a unique location undetermined. Forty-four names stayed open. An independent reader decoded the original XYZ point payloads and label lines for all 169 tickets. [Evidence scopes and outcomes](studies/hsr_scope_of_location/REPORT.md)

## What happens after one missed look?

Of 88 recorded origins with two further visits available, 49 names were missed on the initially searched surface. Searching all same-date supports would have found 22 of those names. Of the other 27, 18 appeared on a later date. A permanent “gone” memory produced 98 future answers, 61 contradicted by a same-date name observation and 37 unresolved. With a budget of two future support reads per target and date, scoped and full-history policies that ranked by the same last support recovered 24 of the 98 requested locations. A simple fresh search also recovered 24.

On 70 subsequent shared-work-order queries, a dormant target that accepted a teammate's incidental observation and a proactive target both recovered 30 current names. Their future evidence costs were 89 and 115 unique pooled bundles within the replay windows. Never reconsidering a miss, accepting incidental evidence and actively purchasing evidence implement different rights. The counts depend on the measured annotations, which work orders share each view, and the stated read budget. Neither sample counts nor overlapping windows represent independent hardware deployments. [Multi-visit memory, comparator counts and cost accounting](studies/hsr_semantic_memory/REPORT.md)

## When both attempts use one uncertain receiver

The receiver study uses 102 fitting and 479 held-out pairs of actual OpenLORIS station returns. Under a shared unknown packet-erasure probability, both observations may be lost; the probability of this joint event has a quadratic term. At the low acquisition price, checking only probabilities zero and one half understated the fitted worst regret of the returned policy as 0.005173. Direct comparison against the informed planner reached 0.006030 at probability 0.380556. The policy optimized over the continuous interval attained 0.005436. In the primary price setting the endpoint solution already attained the continuous optimum of 0.042577. On the low-cost held-out panel the midpoint control had zero maximum excess, compared with 0.013333 for the continuous-robust policy. Erasures are imposed on real recorded signs. Physical routes were fixed by the original collection. [Full receiver analysis, matched baselines and gap checks](studies/shared_rate_two_station/REPORT.md)

## Reproduce all three from the source releases

Linux, Python 3.10+, NumPy, SciPy and system curl suffice for these follow-ups. From a clean checkout, install the repository's pinned dependencies. The default command fetches the original source files into a reusable cache. Pass an empty work directory to retain the regenerated outputs, including detailed local checks on individual measurements.

```sh
python3 -m pip install -r requirements.txt
python3 reproduce_evidence_scope.py all --cache ./mobile-source-cache --work ./scope-results
```

The HSR mode downloads the 1,054,606,853-byte publisher archive and verifies its MD5. A previously downloaded copy can be reused with `--obchange-zip /path/to/ObChange.zip`. Its two analyses need the annotated point archive. The receiver mode can use a previously checked OpenLORIS cache; a new cache triggers the pinned original-author reconstruction. The individual modes are `hsr` and `receiver`. The final `v71_verification.json` records the independent checks. Run `sha256sum -c EVIDENCE_SCOPE_FILES.sha256` from the repository root to check the public supplement.

The public repository contains code, frozen protocols, group summaries and abstract observation-to-action policies. The original HSR point clouds come from Edith Langer's 2022 ObChange dataset at TU Wien under CC BY 4.0. The OpenLORIS data authors publish their recordings under CC BY-ND 4.0. Each original data archive and the detailed replay tables can be obtained or regenerated locally. [TU Wien publisher record and citation](https://doi.org/10.48436/y3ggy-hxp10) · [OpenLORIS authors' access terms](https://github.com/lifelong-robotic-vision/OpenLORIS-Scene/blob/master/download.md)
