# Two meanings of a certified checkpoint

This is a post-hoc reanalysis of the registered K=16 latent-correctness study. Of the 479 heldout jobs, **19 have no checkpoint that maximizes the historical model under every admissible completion**. Another **16 have a commonly optimal checkpoint, but the prescribed tie breaker can select a different checkpoint at an endpoint**. Together these give the 35 jobs where the original study cannot certify an invariant tie-broken output.

Let D be early minus late reward summed over sixteen records per candidate. The shared method computes the exact integer interval [L,H] after canceling common records. Early is weakly optimal for every completion if L≥0. Late satisfies that condition if H≤0. For the original rule, early also needs L>0 when late is preferred at equality. Likewise, late needs H<0 when early is preferred at equality. A strict crossing L<0<H leaves no common maximizer. A zero interval makes both actions weakly optimal and the specified tie preference still selects a fixed one. Unknown historical outcomes range independently across distinct source records. The objective is the finite historical model. Neither result certifies real-world physical optimality.

## Post-hoc, common weak maximizer

| Method | Certified work orders | Unresolved | Cold historical lookups |
|---|---:|---:|---:|
| Full model, sharing respected | 460 | 19 | 13,060 |
| Separate action bounds | 389 | 90 | 10,633 |
| Separate bounds, equal supports recognized | 401 | 78 | 10,441 |
| Shared bounds | 460 | 19 | 8,020 |

## Registered, invariant tie-broken output

| Method | Certified work orders | Unresolved | Cold historical lookups |
|---|---:|---:|---:|
| Full model, sharing respected | 444 | 35 | 13,060 |
| Separate action bounds | 371 | 108 | 10,693 |
| Separate bounds, equal supports recognized | 383 | 96 | 10,501 |
| Shared bounds | 444 | 35 | 8,291 |

The 444 invariant tie-broken outputs include 104 jobs where both stations tie throughout. Thus 444 should not be described as the number with a uniquely optimal station. Bounds that ignore correlations can leave a job unresolved even when a fully shared model certifies a choice. All tables include the same 479 legal jobs, the same three assigned calibration revisits, and the same twelve heldout revisits including three with zero eligible jobs.

The independent checker reconstructs the K=16 model from the measured calibration records, enumerates all attainable pairs of integer scores by grouping interchangeable unknown bits, and takes the intersection of the maximizers. It separately records the set of outputs yielded by the fixed preference. It checked 1,916 frozen method–ticket tie outcomes, 96 method/definition/visit counts and 13,824 small bounded problems with five explicitly named endpoint examples. Per-visit counts and an input digest are in weak_optimality.json. The two new outputs have their own expected hashes. All twelve previously published study-output digests are retained.

## Sensitivity to when historical records become available

The OpenLORIS FAQ says that the authors added random timestamp offsets. It does not establish that timestamps from different scenes preserve real calendar order. The original study separated calibration visits and evaluation visits by design. The following stricter sensitivity comparisons use the **published playback clock**. The two stations and their registered schedule are given before the controller decides. Among assigned calibration visits the corridor visit ended last on this clock; it yielded no action records. The 98 earlier eligible queries also predate the end of the home calibration, which contributed records. [OpenLORIS FAQ, final question](https://lifelong-robotic-vision.github.io/dataset/scene.html).

All comparisons use K=16. Each cell below shows shared / identity-aware separate certificates, except the last two columns which use the exact shared model.

| Frozen calibration bank, published playback cohort | Tickets | Common weak maximizer | Invariant tie-broken output | Endpoint only | No common maximizer |
|---|---:|---:|---:|---:|---:|
| After all calibration visits finished | 381 | 365 / 311 | 351 / 295 | 14 | 16 |
| Earlier (93 cafe, 5 office) | 98 | 95 / 90 | 93 / 88 | 2 | 3 |

Refitting for each evaluation visit gives the following sensitivity check. The published-past-only bank admits calibration visits only if they ended before that evaluation visit began. The stricter within-scene bank additionally requires a shared environment and a smaller official visit number. No previously heldout evaluation outcomes ever enter training. Visits with fewer than 16 eligible training entries receive no model and remain in the denominator.

| Training bank available at each evaluation visit | Legal | Modeled | No model | Common weak maximizer | Invariant tie-broken output | Endpoint only | No common maximizer on modeled jobs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier on published clock, pooled across environments | 479 | 479 | 0 | 463 / 409 | 449 / 393 | 14 | 16 |
| Same scene, earlier visit number and earlier on published clock | 479 | 379 | 100 | 369 / 342 | 359 / 337 | 10 | 10 |

The 98 earlier queries could use only the 24 office calibration action records in the pooled past-only fit. All 98 then had an invariant model choice under both bound algorithms. The separately fitted witnessed-report model yielded 44 corroborated readings on them, identical in count to nearest-station selection. On the later 381, the witnessed model yielded 164 versus 160. The within-scene fit left all 93 cafe and seven corridor tickets without a model. On its 379 modeled tickets the witnessed model yielded 164 corroborated reports, compared with 160 for the nearer-site rule. These are descriptive model sensitivities. Genuine cross-scene collection chronology requires additional data from the recording team.
