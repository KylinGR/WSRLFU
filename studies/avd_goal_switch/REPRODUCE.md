# Rebuild the target-switch comparison

Use the original Schmid source commit 86f684643cab23337d3aca5deb6e164fae52c63b, preserved camera data and frozen recurrent checkpoint from the sibling studies avd_recurrent_history and avd_recurrent_transfer. Their local provider instructions obtain both the original .meta/.index/data files and the unmodified conversion main.npz. Do not redistribute the original weights, camera feature archive, or complete source-indexed paths. This study has no training step. [Original AVD controller and archive](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)

Run from the avd_goal_switch directory, with REPO the pinned author repository, WEIGHTS main.npz, CHECKPOINT the restored original TensorFlow folder, W an empty work directory, and F/T the discovery and transfer source work directories. F contains data/ActiveVisionDataset and output/official_sealed.json.gz built by avd_recurrent_history/official_jobs.py. T contains native/ActiveVisionDataset, actor and masked-traces from avd_recurrent_transfer. Variables for PYTORCH (PyTorch 2.6 + CUDA, no TF32) and PYGRAPH (tensorflow-cpu 2.15.1 and SciPy) follow the upstream instructions. Python 3 with NumPy/SciPy suffices for all output checks except native graph execution and actor generation.

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    mkdir -p "$W"
    python3 prepare.py "$F/data/ActiveVisionDataset" "$W/familiar-actor"
    "$PYTORCH" actor.py familiar "$REPO" "$W/familiar-actor" "$WEIGHTS" "$F/output/official_sealed.json.gz" "$W/familiar.json.gz"
    "$PYTORCH" actor.py unfamiliar "$REPO" "$T/actor" "$WEIGHTS" "$T/masked-traces" "$W/unfamiliar.json.gz"
    for cohort in familiar unfamiliar; do
        if test "$cohort" = familiar; then DATA="$F/data/ActiveVisionDataset"; else DATA="$T/native/ActiveVisionDataset"; fi
        python3 score_switch.py "$DATA" "$W/$cohort.json.gz" "$W/${cohort}_results.json"
        python3 verify.py "$REPO" "$DATA" "$W/$cohort.json.gz" "$W/${cohort}_results.json" "$W/${cohort}_verification.json"
        python3 compare_goals.py "$DATA" "$W/$cohort.json.gz" "$W/${cohort}_scope.json"
        python3 command_control.py "$DATA" "$W/$cohort.json.gz" "$W/${cohort}_commands.json"
        "$PYGRAPH" native.py "$REPO" "$DATA" "$CHECKPOINT" "$W/$cohort.json.gz" "$W/${cohort}_results.json" "$W/${cohort}_native.json"
        "$PYGRAPH" native.py "$REPO" "$DATA" "$CHECKPOINT" "$W/$cohort.json.gz" "$W/${cohort}_results.json" "$W/${cohort}_scope_native.json" --scope "$W/${cohort}_scope.json"
    done

Compare the twelve generated JSONs with their released aggregate copies. Codes in the public examples are indices into the source scans' sorted camera filenames. Independent source verification uses the actual author Environment.step and strict name reward on every candidate old-view route for both interfaces; it disables only image materialization there to avoid duplicate I/O. The separate native graph check restores .meta and original weights, reads real images' native features and drives the original environment without reusing the GPU model's decisions. Source images, embeddings, full event tapes and checkpoint tensor payloads are excluded from the aggregate package.

The manuscript’s two strict IoUs, six camera changes and endpoint commands come from an additional source check on the named matched example:

    python3 witness.py "$REPO" "$T/native/ActiveVisionDataset" "$W/unfamiliar.json.gz" "$W/unfamiliar_scope.json" "$W/witness.json"
