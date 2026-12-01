# Reproduce the selective historical reader

Use the repository's source-verified HSR reconstruction to create the closed-loop work directory and the processed visual directory. The former contains the source-checked trace, surface metadata and historical surface directory. The latter contains the original colored PCD files under current_geometry, outside-room galleries and private evaluation assets. The top-level reproduction command and requirements are in the release README. For a manual run from the repository root, set WORK and VISUAL to those two directories and OUT to a fresh writable directory. Only the scorers and independent validators need the hidden evaluation assets.

    HERE=studies/hsr_partial_appearance
    GEO="$VISUAL/current_geometry"
    PRIOR="$WORK/traces.json.gz"
    export OPENBLAS_NUM_THREADS=1
    mkdir -p "$OUT"
    python3 "$HERE/run.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/blocks.gz" "$OUT/results.json"
    python3 "$HERE/audit.py" "$WORK" "$VISUAL" "$GEO" "$OUT/blocks.gz" "$PRIOR" "$OUT/verification.json"
    python3 "$HERE/permanent.py" acquire "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/permanent.gz"
    python3 "$HERE/permanent.py" score "$VISUAL" "$OUT/permanent.gz" "$OUT/permanent_results.json"
    python3 "$HERE/quantized.py" acquire "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/quantized.gz"
    python3 "$HERE/quantized.py" score "$VISUAL" "$OUT/quantized.gz" "$OUT/quantized_results.json"
    python3 "$HERE/representation_audit.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/permanent.gz" "$OUT/quantized.gz" "$OUT/representation_verification.json"
    python3 "$HERE/archive_sizes.py" "$WORK" "$VISUAL" "$GEO" "$OUT/archive_sizes.json"
    python3 "$HERE/progressive.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/progressive_results.json"
    python3 "$HERE/codec_ablation.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/codec_ablation_results.json"
    python3 "$HERE/ambiguity.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/ambiguity_results.json"

For exact-byte indistinguishability, set SOURCE_ZIP to the original validated ObChange ZIP. The first command below saves locally reproducible counterexample recipes and the second checks them against native source data.

    python3 "$HERE/ambiguity_wire.py" "$WORK" "$VISUAL" "$GEO" "$PRIOR" "$OUT/wire_results.json" "$OUT/witnesses.json.gz"
    python3 "$HERE/verify_wire.py" "$SOURCE_ZIP" "$VISUAL" "$PRIOR" "$OUT/wire_results.json" "$OUT/witnesses.json.gz" "$OUT/wire_verification.json"

The public numerical records can be compared with each newly generated JSON. A record is charged once per independently replayed window. Competing policies can register different records after their histories diverge. The complete archive also includes role-specific, per-room, storage, curve and same-history readouts beyond the primary counts in the paper. Consult WIRE_WITNESS_AUDIT.md for interpretation of compatible descriptor pairs.
