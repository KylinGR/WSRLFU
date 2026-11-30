# Reproduce the learned mobile-view study

The published sufficient statistics need Python 3.10+ and NumPy. For a strict copy comparison use NumPy 1.26.4. The scripts write outputs in their own directory. Work on a fresh copy when checking the supplied artifacts. From studies/learned_view_evidence run:

```sh
python lock_experiment.py verify
python evaluate.py calibrate
python evaluate.py run
python stream_audit.py > stream_audit.json
```

The first command checks the exact frozen study rules, observer and source extraction dependencies. No pickle is loaded for the default numerical procedure. No network or GPU is required. In the public release, row identifiers are sequential study keys; the inputs omit per-object box coordinates, exact IoUs, source video paths, image timestamps and pixel data. Each visit retains the ordered nine source signs, a 0/1 witness flag in the iou slot (equivalent to applying the preregistered ≥0.50 criterion), quantized signed outputs, and missing-frame status. This reproduces all reported primary, comparative and risk-sensitivity tables, paired bootstrap intervals, and purchase traces. The public registry separately lists source IDs needed for user-initiated retrieval. Re-extraction from public records may allow relinking; the numerical files assert no irreversible anonymity of the source videos.

## Optional source-to-observer regeneration

Use PyTorch 2.6.0, torchvision 0.21.0, Pillow, NumPy 1.26.4, scipy, joblib, and scikit-learn 1.7.0, with BLAS and OpenMP set to one thread for byte comparisons. An NVIDIA RTX 4090 was used. Fetch the official ARKitScenes threedod metadata CSV from the authors; its SHA-256 is 657020f2d1119220b5068176ffc7298a8585076468407b60d8f5e3e6223442ca. The included registry can be used directly. All upstream visual weights and source measurements are obtained separately from their publishers. The two visual backbones are torchvision Faster R-CNN R50 FPN v2 COCO_V1 (SHA-256 dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf) and ResNet-18 ImageNet-1K V1. The supplied observer.joblib contains the fitted lightweight study estimator, not the pretrained image networks. Load it only after verifying the study hashes. [ARKitScenes data access](https://github.com/apple/ARKitScenes/blob/main/DATA.md) · [COCO detector](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) · [ImageNet encoder](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html)

By default the source, frame-feature, and optional full-archive caches are outside the repository under the system temporary directory. Set LEARNED_VIEW_FRAMES, LEARNED_VIEW_FEATURES, and LEARNED_VIEW_ARCHIVES to absolute storage directories if desired. The prepared input contains three temporally registered RGB/depth pairs and author annotations per visit. An exposure-selection failure is retained. The default acquisition command uses 32 workers; reduce this for a slower local connection. The published study fitted the observer only on the 700 training visits and froze it before opening calibration. A user reproducing the acquisition can run:

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python register.py /path/to/official/metadata.csv
python acquire.py training
python views.py training
python model.py fit
python lock_experiment.py verify
python acquire.py calibration
python views.py calibration
python model.py calibration
python evaluate.py calibrate
python acquire.py test
python views.py test
python model.py test
python evaluate.py run
python stream_audit.py > stream_audit.json
python live_replay.py
```

The source-record and in-memory-fit folders should be writable. Source re-extraction locally produces original file IDs and rectangles; do not redistribute these files in place of the minimized public numerical inputs. A different numerical environment may produce slightly different raw detector scores or fitted serialized bytes. The provided frozen checkpoint and sufficient statistics support exact score-level reproduction independently of this hardware.

For the optional original geometry audit, clone the Apple ARKitScenes source and check out commit 474aaa83d7b1c9080619d8485de2d7c885c01fc5. With its upstream dependencies (including OpenCV) installed and source caches complete, run the following. Only the authors' own code is invoked locally; the release includes no third-party geometry implementation or raw object annotations.

```sh
python apple_audit.py --official /path/to/ARKitScenes > apple_audit.json
```

The 383-visit geometry audit reported 3,447 verified frame/class references, including 345 positives, 3,031 negatives and 71 indeterminate. The supplementary first-16-visit execution check ran 213 visual inferences on demand across 96 questions and matched every registered paid trace. The risk procedure itself uses registered rounded grades, not raw probabilities. Preregistered scientific criteria and observed failures appear in PROTOCOL.md and REPORT.md.
