# Rebuild the independent transfer cohort

Use the source checkout and original checkpoint from the sibling [recurrent study](../avd_recurrent_history/REPRODUCE.md). The camera and visual features come from the same native 6.36 GB Schmid author archive as the discovery study. Use an empty writable WORK directory. REPO points to the Schmid code checkout pinned to commit 86f684643cab23337d3aca5deb6e164fae52c63b. WEIGHTS_NPZ is the source checkpoint converted by avd_recurrent_history/export_weights.py, with four frozen core facilities shared with the sibling study. CHECKPOINT_DIR contains the original .meta, .index and data tensor files. PYTORCH uses Python 3.10, NumPy, PyTorch 2.6 and a CUDA device. PYGRAPH uses Python 3.10, tensorflow-cpu 2.15.1, NumPy and SciPy. An ordinary Python environment with NumPy and SciPy runs the source checks, and Matplotlib draws the optional geometry figure.

From this study directory execute these commands. Source interfaces, original per-image traces, full native Q vectors and exact old camera records are produced locally. The versioned numerical output consists of aggregate scores and the limited five-example derivatives shown in the paper. The actor receives no named masks or ground truth. A second optional pass independently reexecutes with the unmodified author file structure to verify strict equality.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 prepare.py "$AVD_ARCHIVE" "$WORK/native"
    DATA="$WORK/native/ActiveVisionDataset"
    python3 mask_labels.py "$DATA" "$WORK/actor"
    "$PYTORCH" collect.py "$REPO" "$WORK/actor" "$WEIGHTS_NPZ" "$WORK/masked"
    "$PYTORCH" collect.py "$REPO" "$DATA" "$WEIGHTS_NPZ" "$WORK/original"
    python3 score.py "$REPO" "$DATA" "$WORK/masked" "$WORK/results.json" "$WORK/jobs.json.gz"
    python3 verify_driver.py "$REPO" "$DATA" "$WORK/masked" "$WORK/jobs.json.gz" "$WORK/native_driver_verification.json" --second-traces "$WORK/original"
    python3 positions.py "$DATA" "$WORK/masked" "$WORK/geometry.json"
    "$PYGRAPH" native_graph.py "$REPO" "$DATA" "$CHECKPOINT_DIR" "$WORK/masked" "$WORK/jobs.json.gz" "$WORK/geometry.json" "$WORK/pose_native_graph.json" "$WORK/native_graph_verification.json"
    python3 pose_summary.py "$WORK/geometry.json" "$WORK/pose_native_graph.json" "$WORK/pose_summary.json"
    python3 figures/make_witness.py "$WORK/geometry.json" "$WORK/pose_native_graph.json" "$WORK/figures"

Compare results.json, native_driver_verification.json and native_graph_verification.json to the released files. pose_summary.json contains exact source geometry plus Q and state norms from native TensorFlow; floating-point output at the last few places can depend on the CPU kernel. The graphic uses only source coordinate and annotation rectangles. Cite the original AVD creators and Schmid et al. for use of their derived inputs. This study distributes no source photos, point coordinates at scale, raw neural features, raw task trajectories, or checkpoint weights. [Original AVD paper](https://arxiv.org/abs/1702.08272) · [Schmid et al. source and data download](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)
