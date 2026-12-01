# How many original DINOv2 templates does a mobile-robot report need?

On 169 adjacent-visit HSR position requests, the frozen fusion of DINOv2-small and handcrafted scores signed 62 proposals, of which 49 passed the original point-mask location verifier. We used the exact signed proposal index or open state for every request as the reference. Preserving a mistaken signed identity counts as exact policy reproduction and is reported separately from verified recognition.

Across 26 published physical RGB-D surveys in five rooms, the frozen representation contains 3,621 current proposal embeddings and 217 labeled historical exemplar embeddings. Each descriptor is 384 signed float32 numbers produced from three orthographic projections of native colored points. The independent room folds re-use exemplars for other folds' galleries. There are 1,037 charged fold--record combinations after caching. Current proposals and the classical half of fusion remain shared exact inputs. The learned study has a single decision per request and does not measure subsequent trajectory changes. [ObChange](https://doi.org/10.48436/y3ggy-hxp10) · [DINOv2](https://arxiv.org/abs/2304.07193) · [DINOv2-small checkpoint](https://huggingface.co/facebook/dinov2-small)

## When the prior exemplar and the other-room gallery are both coarse

Each policy receives the same current observations, calibrated per-room cutoffs and gallery membership. The reversible actor reads one original template at a time when the possible decisions still disagree. Cache hits carry over across the held-out room's requests. A permanent actor keeps its decision open when it cannot certify a specific proposal or open state. Naive substitution reads only a quantized estimate and applies the original cutoff.

| Bits | Reopened templates / 1,037 | Requests needing a fresh original / 169 | Reversible bytes | Permanent signed / native verified | Naive outputs changed / native verified | Naive bytes |
|---|---:|---:|---:|---|---|---:|
| 2 | 856 | 105 | 1,565,279 | 0 / 0 | 14 / 52 | 166,957 |
| 4 | 505 | 43 | 1,145,722 | 14 / 9 | 2 / 50 | 266,509 |
| 8 | 53 | 5 | 676,685 | 58 / 45 | 0 / 49 | 465,613 |

All three reversible policies matched the original 169 decisions, including 107 open reports and all 62 precise signed proposal indices. Eager storage and retrieval of all relevant learned originals cost 1,533,141 bytes as the sum of independent five-fold workloads. At eight bits, the 676,685 bytes divide into 598,349 header bytes and 78,336 original bytes. Caching permits the 169 requests to share exact or coarse exemplars. Eight-bit reversible storage, if both the runnable coarse index and originals must be kept for every relevant source, rises to 2,131,490 bytes. Permanent storage uses 598,349 bytes. Permanently discarding originals lost four verified signatures and never issued an alternative signed proposal. Naive eight-bit reading empirically returned the exact same decisions for less traffic and storage. It does not certify which decisions hold for other compatible originals. Two-bit naive returned three more verified locations than the reference, while changing 14 exact outputs, including 11 new signatures and two substitutions between signed proposals. The method adapts access to reproduce a chosen application policy. It does not optimize the choice of recognition policy itself.

## When the other-room gallery remains fully available

The exact shared gallery costs 1,283,284 bytes across folds in all arms. The 169 distinct ticket-specific exemplars cost 249,857 additional bytes at eager resolution.

| Bits | Prior exemplars reopened | Reversible total including common gallery | Permanent signed / native verified | Naive outputs changed | Permanent total including gallery |
|---|---:|---:|---|---:|---:|
| 2 | 100 | 1,479,970 | 14 / 10 | 5 | 1,332,125 |
| 4 | 22 | 1,380,868 | 46 / 35 | 0 | 1,348,349 |
| 8 | 1 | 1,382,279 | 61 / 48 | 0 | 1,380,797 |

Keeping the gallery exact shifts the eight-bit workload to a single ticket-specific exact fetch. Fine-grant counts alone obscure the cost of the common gallery. The complete byte totals include it. The five held-out rooms, fixed detector and rendered point samples limit transfer. The quantities measure independently encoded historical records and shared caches, and exclude current observation traffic, physical latency and energy.

## Why the certificate works for negative coordinates

For each 48-coordinate signed block, decode the quantization center q and store n = ||v|| and r = ||v−q|| for the true block v. Its projection onto the direction a = q/||q|| equals s = (n² + ||q||² − r²)/(2||q||). For any signed query x, the remaining dot-product magnitude is bounded by sqrt(n²−s²) times the norm of the component of x orthogonal to a. Intersect the resulting lower and upper bounds with the signed coordinate quantization box and the ball of radius r about q, then sum across blocks. In a zero or poorly conditioned center block use the ordinary norm, ball and box bounds. The implementation widens intervals for floating-point arithmetic, including the rounding of native float32 matrix products.

Cosine distance is a decreasing function of the dot product. The fused decision score increases with candidate's class-positive distance and decreases with its class-negative competitor distance. Opposite endpoints therefore enclose the score. When all admissible proposal winners fail the cutoff the decision is open. A unique admissible winner that passes the cutoff under its worst admissible separation can be signed. An ambiguous case reopens a potentially decisive template or, under permanent deletion, leaves the decision open. This test is sufficient and can request details even when tighter joint bounds would already determine the decision.

The audit checks 509,196 source current-to-history distance entries per bit setting against the original matrix and vector arithmetic. It also generates distinct, signed-compatible vectors by rotating interior coordinates while fixing block extrema, norm, residual norm and scalar cells. Across resolutions, 41,250 such dot-distance checks passed, including sign-reversed queries. The monitor observed all 3,042 ticket/strategy assignments, all 1,537 exact grants and independently measured 20,203 charged records. Access to exact records is absent from the permanent and naive actor interfaces. The source, predeclared protocol, full per-fold table, receipt hashes and independent audit are available in this directory.
