# Reproduction

Use Python 3.10 with NumPy 1.26.4, MuJoCo 3.4.0 and ONNX Runtime 1.20.1. The original Go2 runtime and Unitree geometry follow the matched-station and two-floor studies listed with SHA-256 in lock.json. The motor-level environment is needed for new integrations. The main analysis and independent audit require only NumPy and the archived logs.

From this study directory, re-score the 128 layouts and audit every new optical and physical trace.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python analyze.py
python audit.py
```

For native reproduction, make a separate copy of the repository with the study dependencies and original lock. In the copy, move the pre-existing test_raw directory aside, then run the two commands below. The first re-integrates the 512 main trajectories. The second runs 32 counterfactual missions and compares the paid observations and choice to their original paired trials. Re-run the two scoring commands to compare with the archived JSON results.

```sh
python collect.py test --workers 16
python counterfactual.py
```

The development sample is reproduced by `python collect.py dev --workers 6`. It is excluded from every statistical result. The protocol lock is preserved with its original date; issuing a replacement lock would create a new experiment.
