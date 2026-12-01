# Reproduction from the research root

The code requires Python 3, NumPy, SciPy with HiGHS mixed integer support, a Linux `/proc` for process RSS, and the existing deferred_receipt_model Python sources. The native Go2 verification requires `studies/rgb_alias_option/fit_records.json` and `studies/door_probe_patrol/fit_table.json`. Inputs are local. The benchmark compares the old complete-policy LP; a sparse generic Bellman MIP; a continuous one-parameter-per-site dynamic program with shared groups; and full-information ordinary Bellman computation. Set numerical thread counts explicitly, mirroring the benchmark worker configuration.

```
sha256sum -c studies/recourse_scaling/protocol.sha256
sha256sum -c studies/recourse_scaling/native-extension.sha256
OPENBLAS_NUM_THREADS=1 python3 studies/recourse_scaling/benchmark.py
OPENBLAS_NUM_THREADS=1 python3 studies/recourse_scaling/verify.py
OPENBLAS_NUM_THREADS=1 python3 studies/recourse_scaling/native_preview.py
```

Benchmark wall times and peak memory are machine- and load-specific. Exact case-8/9 generic MIP incumbent values and numbers of processed nodes may vary inside the resource window. The independent validation reruns Bellman values at all claimed maximizers and checks any reported MIP bound interval against the specialized exact solution. Every root diagnostic and actual held-out calibration number is preserved in the JSON files. Under the recorded solver stack all prespecified larger guards and four actual directed timeouts occurred, and all completed optimization comparisons agreed within 1e-7. The structured method supports independent groups whose subtrees each depend on a single scalar. Changes which violate that assumption should use the general method instead.
