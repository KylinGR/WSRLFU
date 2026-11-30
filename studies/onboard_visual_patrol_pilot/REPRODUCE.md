# Reproduce the two-storey visual patrol

The active confirmation is the direct-view freight berth. A second, simpler two-lamp scene is development only. This study reuses the two-storey Go2 trajectory controller, free-base collision model, articulated head, 12 learned gait outputs, physical lift and doors. The source dependency hashes in lock.json identify the existing project dependencies as well as the new model and protocol. Use a writable copy with these assets in the original relative locations. The native simulation environment used Python 3.10, MuJoCo 3.4.0, ONNX Runtime 1.20.1, SciPy 1.15.3, Pillow and NumPy. An EGL device is needed for the on-board RGB renders.

From the study directory, move the retained acquisition outputs aside in a disposable copy if full reacquisition is desired. Each physical integration owns its own body, motor, cameras and cargo state. Every selected frame, its native pixel checksum and the free-body, lift/gates and cargo trace are preserved. The archived model is a small JSON observer, with no third-party visual network.

```sh
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python lock.py
python trial.py fit --workers 12
python fitted.py
python lock.py
python trial.py test --workers 12
python analyze.py
python audit.py
```

With the saved runs, analyze.py regenerates all registered comparisons and confidence intervals from the per-mission numerical logs. audit.py starts from saved RGB PNG and integrates no new missions. It independently validates every RGB extraction, replays the actual report and riding decisions, and reads each native trajectory's moving loaded-platform evidence. The field labelled audit_pixels_clear_occupied was rendered only after the final route/report, by restoring the snapped camera state. The controller receives only the RGB feature vector, so the separately labelled audit never influences its purchases. Additional per-bin and conditional uncertainty analyses are descriptive. Figure generation requires matplotlib and reads native development images directly; no external scene image is used.

```sh
python figure.py
```

For the illustrative cargo figure, the blocked and open native examples are atrium_development/001/selective and /003/selective. They share their initial physical variables and actual cargo movement; only the shelf position differs. The chart plots native body height with dot annotations at the image times. The development records are excluded from all confirmation estimates. The retained folder incomplete_geometry_diagnostic documents an earlier MJCF compilation issue (identity local poses on newly added world fixtures did not move under runtime position edits); the source now provides nonidentity fixture positions with compiled-position assertions. During creation of the freight bay we also diagnosed a lower dock impinging on the elevator sill and a shelf overlapping a moving gate. The registered floor and shelf separate these geometries. The cargo is a constrained force-driven trolley carrying an orange rigid crate. Fixed contact-bearing geometry and the guide prevent treating its terminal state as a mere floor label. This experiment does not drive the quadruped into the cargo or put an actual robot in an occupied building.
