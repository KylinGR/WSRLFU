# Reproduce the two-floor priced-archive experiment

The portable numerical audit needs Python 3.10+, NumPy and SciPy. It consumes native branch records in native/fit and native/test. The live audit additionally uses the published two-floor Go2 stack, MuJoCo 3.4.0, ONNX Runtime 1.20.1 and Pillow. The separately generated vector figure uses Matplotlib. The native parent modules are rgb_alias_patrol, window_belief_search, transfer_window, onboard_visual_patrol_pilot, and the complete original multifloor quadruped stack and its licensed robotics assets referenced by the v5 reproduction instructions. Training and testing seeds are disjoint. Each independent physical unit is a randomized layout. A source/wing swap, photograph, omission fee or nominal drift is an intervention within that layout.

Run commands from this study directory. Keep the original outputs when auditing, or run in a separate checkout for regeneration.

```sh
python analytic.py
python evaluate.py seal
python evaluate.py score
python independent.py
python envelope.py
python continuous_audit.py
python transfer.py
python audit_native.py
python figure.py
```

The empirical gate compares the declared baseline against negative and positive controls. Inspect results.json → primary and grid → late12/8/0.15/0.15/90. Each interval is a stratified paired bootstrap of 12 complete held-out layouts. Time and fees have separate units/columns. The compact leaves contain root-to-finish physical time already, including any latency spent waiting in place. The generic latent-world enumeration in independent.py starts from complete training outcome atoms and explicitly conditions on observations and old archive replies. continuous_audit.py independently generates all admissible vertices from inequality intersections, calls the generic oracle there and checks weak action ties; a separate linear program verifies the full-policy minimax bound. The candidate-policy transfer study uses held-out comparisons only after training policies and their mixtures were fixed.

To independently reacquire every native branch, restore the original parent geometry and gait stack in a writable checkout with the same studies directory layout. Use an EGL-capable render driver with the documented asset locations. To force re-integration, use an empty native directory in that checkout. Each completed case writes an atomic JSON record. The exact observed control sequence, timer, RGB digests, support checks and carrier/motor digests are in each record. The 1,728 formal fit and test branch records each cover both cargoes and both simulated terminal shutter conditions at the same actually attained pose. They do not distribute raw images for every counterfactual branch; individual live runs retain their original PNGs, full trace and carrier arrays. The actual synthetic shutter was rendered 0.35 m in front of the optical receiver. Hardware was not used for this experiment.

```sh
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python native_run.py dev 2
python native_run.py fit 12
python evaluate.py seal
python native_run.py test 12
python evaluate.py score
python live.py 12
python live.py verify
```

Evaluation policies select actions based only on their purchased archive replies, own elapsed time and measured wing symbol. The simulator stores inaccessible maintenance/cargo facts on the environment side to generate physical observations and score them. In the 72 independently integrated live runs a transmitted frame is read and signed at the exposure; the evaluator later reconstructs both shapes/shutters and checks the raw array identity. Same-path runs from competing policies also check equality of their carriage, motor, exposure, decision and time. The historical-to-current flip distribution is a controlled intervention. It is not estimated from real quadruped failure logs.
