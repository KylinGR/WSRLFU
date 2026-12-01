# Can the stored bytes determine the full reader's answer?

Each row below covers all 389 nonempty named-object decisions on the frozen full-reader patrol. For each decision we test what its header alone determines, holding the current acquired geometry, old shape, learned gallery and other inputs fixed. The first column counts exact reader decisions certified by interval arithmetic. The second counts calls for which an alternative nonnegative unit descriptor produces byte-identical memory and a different full-reader output. The third restricts those counterexamples to descriptors exactly generated from nonnegative integer color counts with the historical sample size and the reader's native hue smoothing. These counts are constructive lower bounds. Unresolved cases lie between the two bounds.

| Stored appearance | Certified | Different decision at identical bytes | Of those, integer-histogram feasible | Neither certified nor disproved |
|---|---:|---:|---:|---:|
| Four block moments | 105 | 84 | 47 | 200 |
| 1 bit per bin and radius | 89 | 222 | 45 | 78 |
| 2 bits per bin and radius | 204 | 95 | 10 | 90 |
| 4 bits per bin and radius | 325 | 18 | 1 | 46 |
| 8 bits per bin and radius | 384 | 0 | 0 | 5 |

Four blocks send 64 bytes. The quantized headers send 18, 28, 47 and 85 bytes, respectively, including the float64 residual radius. The earlier tolerance-based sort screen counted 189, 244, 103, 20 and 0 switches. Floating-point summation can change a header even under a permutation. Only the exact pairs above establish indistinguishability for the serialized interface.

## First use

A repeated call can carry information from an earlier query involving the same template. To remove this source of information we report the first use of each name and template in each patrol window separately. The 158 initial uses comprise 88 original historical cards and 70 newly written cards. The table gives the number certified, the number with a byte-identical alternative, and the number of alternatives with a realizable integer histogram. An initial historical card precedes all patrol decisions in its window. A written card was selected on a previous date.

| Stored appearance | First use, all 158 | First use, 88 original cards | First use, 70 written cards |
|---|---:|---:|---:|
| Four block moments | 32 / 56 / 38 | 18 / 33 / 22 | 14 / 23 / 16 |
| 1 bit | 27 / 102 / 38 | 16 / 55 / 22 | 11 / 47 / 16 |
| 2 bits | 59 / 60 / 8 | 35 / 29 / 4 | 24 / 31 / 4 |
| 4 bits | 114 / 12 / 1 | 64 / 5 / 1 | 50 / 7 / 0 |
| 8 bits | 153 / 0 / 0 | 83 / 0 / 0 | 70 / 0 / 0 |

For an additional history check, the verifier replays each saved alternate against all earlier full-reader queries involving that same named template within its window. The saved alternative preserves all earlier outputs and changes the current output in 68 four-block, 149 one-bit, 74 two-bit and 15 four-bit calls. Restricting to integer-histogram alternatives gives 43, 42, 10 and 1. Other channels, such as a previously viewed raw image of the source, can carry additional information beyond this interface.

## A traceable first-use example

On the first query for the pear in BigRoom visit 4, the original labeled card from visit 3 contains 956 points. The full reader signs current proposal 29 (zero-based). Swapping the counts in achromatic bins 3 and 4 (zero-based indices among the five gray-value bins) changes the decision to open. This alternative leaves the chromatic histogram, count, shape, gallery and current proposals fixed. Both source descriptors produce the same 47 header bytes after four-bit quantization and storing the residual radius. A source reconstruction of this histogram establishes feature feasibility. The alternate is a constructive example in the extractor's input space, not an additional photograph of the pear.

| Check | SHA-256 |
|---|---|
| Both serialized four-bit headers | `6ff3e3496d0d2769a184a4f33355ae5386bd2dbb542580e29f6ff5f1bc7a2de3` |
| Alternative 77-value little-endian float64 descriptor | `4cd9dfb864e0dd885d12c163300aabdc66da6a9170571f1a665bc03106bcdd4b` |
| Locally regenerated per-query recipe log, compressed | `7f98a77d17e1032d18c43b67dd4be63430bb6409efa430f78a49611a6c823035` |

## Reproduce

Use the source-verified v9 HSR preparation linked in the release README. Set WORK to its closed-loop directory, VISUAL to its visual directory, OBCHANGE to the source ZIP, and OUT to a writable directory. The first command runs the sealed historical routes and generates the alternatives. The second decodes the original measured point clouds again, recovers the original current proposals, implements serialization and scoring independently, and checks every alternative, certificate, action and first-use flag.

    HERE=studies/hsr_partial_appearance
    export OPENBLAS_NUM_THREADS=1
    python3 "$HERE/ambiguity_wire.py" "$WORK" "$VISUAL" "$VISUAL/current_geometry" "$WORK/traces.json.gz" "$OUT/wire_results.json" "$OUT/wire_cases.json.gz"
    python3 "$HERE/verify_wire.py" "$OBCHANGE" "$VISUAL" "$WORK/traces.json.gz" "$OUT/wire_results.json" "$OUT/wire_cases.json.gz" "$OUT/wire_verification.json"

The independent replay covers 101 distinct purchased source point clouds and all 1,945 call/header combinations. All 389 original descriptors are exactly reconstructible from integer counts. The compressed case log carries instance names and reconstruction recipes and is generated locally from the publisher's data. The public result files contain aggregate counts and its digest.
