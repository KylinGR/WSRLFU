# Reproduce single-opportunity semantic deferral

Use the original AVD author release and fixed comparator checkout at commit `86f684643cab23337d3aca5deb6e164fae52c63b`. This study depends on the `avd_recurrent_history` checkpoint conversion and exact full-reader replay. Its working directory supplies the verified `main.npz`, extracted two held-out test scenes and `official_sealed.json.gz`. The training archive is the same 6,364,850,522-byte original AVD release used by `avd_learned_search`, whose `mobile_interventional_sources/acquire.py` stage extracts untouched author annotation JSON under `source_members/`.

With a CUDA PyTorch environment containing NumPy and SciPy, from this study directory:

```sh
python prepare.py /data/source-annotations /data/RL_for_AVOS /data/ActiveVisionDataset.tar.gz "$WORK"
python rollout.py train "$WORK"/data/ActiveVisionDataset /data/RL_for_AVOS /data/checkpoint/main.npz "$WORK"
python evaluate.py fit "$WORK"/data/ActiveVisionDataset "$WORK" "$WORK"/fit.json
python rollout.py test /data/heldout/ActiveVisionDataset /data/RL_for_AVOS /data/checkpoint/main.npz "$WORK" --fit "$WORK"/fit.json
python evaluate.py test /data/heldout/ActiveVisionDataset "$WORK" "$WORK"/results.json --fit "$WORK"/fit.json --original /data/checkpoint/official_sealed.json.gz
python verify.py /data/RL_for_AVOS /data/heldout/ActiveVisionDataset "$WORK" "$WORK"/fit.json "$WORK"/results.json "$WORK"/verification.json
```

In the isolated native TensorFlow CPU environment, install `tensorflow-cpu==2.15.1`, `numpy==1.26.4` and SciPy for the original environment implementation. To directly audit stress paths using the unmodified TF graph and original camera/step functions:

```sh
python native_gate.py /data/RL_for_AVOS /data/heldout/ActiveVisionDataset /data/checkpoint/savedweights_pretrained_faster_rcnn_drqn "$WORK"/test_traces.json.gz "$WORK"/fit.json "$WORK"/results.json "$WORK"/native_verification.json
```

The main registered protocol and its secondary paired-value gate were frozen before training and held-out alternative outcomes. Actor traces log the full-model action and the executed action separately. Training and testing have distinct physical houses. The study consumes author-derived features locally. Its aggregate outputs contain counts, model coefficients and cross-checks. The launcher keeps example job records in the local work directory.

For the duplicate-assignment and shared-evidence audit, run:

    python audit_starts.py /data/heldout/ActiveVisionDataset "$WORK"/test_traces.json.gz "$WORK"/start_audit.json

Discovery's 600 catalog assignments correspond to 581 unique physical home–target–start combinations. Test batch alignment reproduces the published-reference all-start subset and all 600 original action paths. The first trial's single near-tie and the choice of resolution are documented in BATCH.md. There are 595 distinct training home–target–start combinations.

## Frozen three-home transfer

Use the sibling avd_recurrent_transfer/REPRODUCE.md up to generation of the label-stripped actor tree, masked all-start traces, author reference jobs and preserved unmasked data. Keep both avd_recurrent_history and avd_recurrent_transfer as sibling directories. W is a local writable directory. T contains actor, masked-traces, native/ActiveVisionDataset and jobs.json.gz from the transfer reference, REPO is the pinned source, WEIGHTS is main.npz, and CHECKPOINT is the directory of original .meta/.index/data. Use this study's unchanged fit.json with the registered SHA-256.

    "$PYTORCH" transfer_actor.py "$REPO" "$T/actor" "$WEIGHTS" fit.json "$T/masked-traces" "$W/transfer_traces.json.gz"
    "$PYTORCH" transfer_score.py "$REPO" "$T/native/ActiveVisionDataset" "$W/transfer_traces.json.gz" "$T/jobs.json.gz" "$W/transfer_results.json"
    python3 transfer_verify.py "$REPO" "$T/native/ActiveVisionDataset" "$W/transfer_traces.json.gz" "$W/transfer_results.json" "$W/transfer_verification.json"
    "$PYGRAPH" transfer_native.py "$REPO" "$T/native/ActiveVisionDataset" "$CHECKPOINT" "$W/transfer_traces.json.gz" "$W/transfer_results.json" "$W/transfer_native_verification.json"

The environment for the two native graph checks must make SciPy available to the author environment. The executed versions were Python 3.10, tensorflow-cpu 2.15.1 and NumPy 1.26.4 on CPU, plus PyTorch 2.6 on a CUDA GPU with TF32 disabled. Deterministic gzip traces hold private source frame IDs and actions. Keep those locally. Verify public JSON output and file-level digests in FULL_OUTPUT_HASHES.json. Frozen model selection retained its first-fit artifact.

For the exact home and cohort utility boundaries, compute:

    python3 utility.py results.json transfer_results.json utility.json
