# Reproduce conditional model access and early-image leakage

Place this overlay over the public v5 repository and run from its root. Python 3.10+, NumPy, SciPy (HiGHS) and Pillow suffice for the numerical and recorded-physics checks. The script verifies the overlay inventory, uses the v5 public summary tables and runs in a fresh temporary directory. No network access, user data, model weights or MuJoCo installation are needed by default.

```sh
python3 reproduce_deferred.py
python3 reproduce_deferred.py --leakage-only
python3 reproduce_deferred.py --full-grid
python3 reproduce_deferred.py --native-asset /path/to/deferred-receipt-native-v1.zip
python3 reproduce_deferred.py --old-native-asset /path/to/live-contract-choice-native-v1.zip
```

The default recomputes the controlled leakage curves, 72 independently summed priced comparisons, exact policy LP checks, prior and schedule updates, the smallest native source-model certificate and both dispatch endpoints from sufficient statistics. The new robot trials are simulated Go2 runs. The source-of-evidence lookup and the hypothetical early leakage are separate studies. The full-grid flag reruns all 96 synthetic multi-preview problems and the computationally heavier three-knot model-query heuristic (several minutes; eight independent workers). Wall-clock benchmarks vary. Other figures and simulator counts are deterministic given the disclosed inputs. Optional raw flags can be combined. The new archive contains the original 192 simulation episodes with their model-acquisition callbacks, PNGs and trajectory arrays, enough to verify every exposure, route and all 96 paired complete motor traces. The older raw flag additionally verifies all 144 final photographs from the previously released online panel. The original v5 compressed inputs retain their names. This wrapper adapts them in its temporary workspace.

For new simulation integrations rather than replay, use an isolated writable copy with the vehicle assets specified by v5. Run the v5 model-asset installation for the Go2 release, install requirements-physics plus SciPy/Pillow and make the original native source paths listed in studies/deferred_receipt_model/fresh_lock.json available. See the existing v5 **OPTION_REPRODUCE.md** for those assets. The checked-in fresh_registry.json contains the exact 24 seeds. Use that registry directly. To avoid reusing old outcomes, start without any fresh_raw directory in the isolated copy. Run:

```sh
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 studies/deferred_receipt_model/fresh_native.py --workers 8
python3 studies/deferred_receipt_model/fresh_eval.py
```

An actual new integration can yield platform-dependent sensor bytes. Compare with the new asset to reproduce original content exactly. The author's full scripts, original designs including the post-result extensions, calibrated priors, source-mask assumptions and failure modes are supplied under studies/deferred_receipt_model and studies/preview_leakage. The two studies add only author-generated files. The supplemental archive contains no outside housing imagery, meshes, third-party programs, or policy weights. Existing v5 source references and license notices continue to apply to the external Go2/MuJoCo/ONNX assets required only for optional reintegration.
