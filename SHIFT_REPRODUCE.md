# Frozen Go2 reader under three independent optical changes

At the public repository root, run `python reproduce_shift.py` using Python 3.10 and NumPy 1.26.4. This restores all 768 individual mission receipts to a fresh temporary directory and recomputes every policy result and bootstrap interval. For checks against every actual on-board PNG and native motion trajectory, obtain `go2-rgb-shift-native-v1.tar.gz` and its checksum companion from the same GitHub release. Compare with [the archive descriptor](studies/go2_rgb_shift/native-asset.json) and run `python reproduce_shift.py --native-asset /path/to/go2-rgb-shift-native-v1.tar.gz`. This optional audit uses NumPy, SciPy and Pillow. The release contains only author-generated synthetic evidence. It reuses the original v3 apparatus and frozen reader without duplicating robot assets, native motion-policy weights or real imagery.

For fresh physical integrations, first reconstruct [the public v3 Go2 apparatus](ONBOARD_REPRODUCE.md) in a writable copy. Restore the upstream robot models, motions and pinned dependencies as in that document, including MuJoCo 3.4.0, ONNX Runtime 1.20.1 and EGL. Copy this study alongside the existing studies. In a directory with no previous test_raw, run the following commands. They generate new physics, camera pixels, late oracle source masks and native trajectories. Each test phase asserts the frozen source and reader digests before launching. Hardware and renderer versions can influence exact floating-point paths or a few image channels. The public summary distinguishes the decision, geometry and byte-identity comparisons.

    cd studies/go2_rgb_shift
    export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python run.py test --workers 10
    python analyze.py
    python audit.py
    python replay.py --workers 4

The appearance shifts manipulate only the synthetic old freight reader's illumination, materials, or camera mount. They are one-factor apparatus sensitivities on the specified nuisance distribution. They supply no real-camera reliability guarantee, and are independent of the new dynamic observation-window experiments.
