# Imperfect RGB terminal receipts

Apply these additional files at the root of the public WSRLFU checkout (patrol-v5.0.0 or later). The three planning modules are byte-identical to patrol-v6.0.0. Use Python 3.10 or newer with NumPy and SciPy. The default command verifies both protocol locks, reconstructs the training model and full, partial and path-specific policies, replays the 60 test layouts, recomputes all 18 operating settings and repeats both the independent linear-program audit and paired layout bootstrap.

    python3 reproduce_imperfect_camera.py

For original-pixel reconstruction also install Pillow (the original run used 12.3.0). Obtain both files from the existing [v5 native release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v5.0.0), verify their names below and use local copies. The reader uses the exact public image functions from three checksum-verified v5 modules. Pixel-only reconstruction uses numerical libraries and does not require the robot simulator or policy weights.

    python3 reproduce_imperfect_camera.py --pixels /path/to/rgb-alias-native-v1.zip /path/to/rgb-alias-direct-native-v1.zip

The program verifies both archive digests, extracts only the required per-route reports and cargo exposures into a temporary directory and recalculates both frozen observation tables byte-for-byte. The compressed observations in this addition contain scalar readouts and original synthetic frame digests. All new outputs are computed in a temporary directory. Source-model fits are compared with numerical tolerance before the frozen original values are used for assessment. Native trajectories and camera exposures are those of the v5 study. New optical conditions are controlled transformations of those terminal photos.

The [scientific report](studies/imperfect_terminal_camera/REPORT.md) gives class counts and uncertainty, the [protocol](studies/imperfect_terminal_camera/PROTOCOL.md) records development and assessment, and the [decision equations](studies/imperfect_terminal_camera/THEORY.md) show how the planner prices misreports and terminal abstentions. Ground truth is supplied by the original simulator's source audit. No household RGB or private human data are distributed.
