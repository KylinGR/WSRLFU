# Reproduce the learned HSR patrol

Use the sibling study directories from this release. Generate the dated native HSR WORK and VISUAL directories using the release's three-visit point-cloud and visual preprocessing instructions. GEOMETRY is the current surface directory produced by that preprocessing (VISUAL/current_geometry). Generate ENCODED with the proposal, card and seal commands in the sibling hsr_learned_partial/REPRODUCE.md. This uses the original ObChange point clouds and the pretrained DINOv2-small encoder.

From this study directory run the following, where PREP is a new working directory. Python and NumPy suffice once the parent native-scoring environment and study inputs are prepared.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python3 prepare.py "$VISUAL" "$ENCODED" "$PREP"
    python3 replay_learned.py collect "$WORK" "$VISUAL" "$GEOMETRY" "$PREP" "$PREP/trace.json.gz"
    python3 replay_learned.py score "$VISUAL" "$PREP/trace.json.gz" "$PREP/results.json"
    python3 verify.py "$WORK" "$VISUAL" "$GEOMETRY" "$PREP" "$PREP/trace.json.gz" "$PREP/verification.json"
    cmp results.json "$PREP/results.json"
    cmp verification.json "$PREP/verification.json"

results.json contains all 18 conditions (11 repeated windows each), per-window values and the separate results of 63 write-suppression interventions. verification.json identifies the gzipped trajectory by SHA-256 and counts both independent rank checks and file-restricted repetitions. The controller sees only requested surfaces. Independent scoring and data preparation also access labels. The learned encoder and field datasets retain their original licenses.
