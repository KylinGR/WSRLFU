# Upstream data, visual models and acquisition

**ARKitScenes.** Gilad Baruch et al., *ARKitScenes — A Diverse Real-World Dataset for 3D Indoor Scene Understanding Using Mobile RGB-D Data*, NeurIPS Datasets and Benchmarks 2021. Apple provides recorded device RGB, depth, camera poses, intrinsics, and manual object cuboids. Our release contains study protocols, our processing code, derived numerical outputs and our fitted observer. Obtain originals from Apple's project under its published terms. This release gives no additional permission to use or redistribute the upstream material. Apple's repository currently points to its license for use of the dataset. The applicable license and notices from the exact checked code revision are included in `notices/`. [Paper](https://openreview.net/forum?id=tjZjv_qh_CE) · [Data access](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md) · [Pinned source/license](https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/LICENSE).

To reconstruct the earlier image records, start in `studies/mobile_view_risk`. Obtain a local environment with NumPy, SciPy, Pillow, torch 2.6.0 and torchvision 0.21.0. Use these commands in a writable study copy with sufficient space; the source and inference programs use separate local cache directories. The dataset or model downloads contact their original providers.

```bash
python freeze.py verify
for part in development calibration test; do
    python source.py "$part"
    python reference.py "$part"
    python vision.py --split "$part" --device cuda:0
    python reference.py "$part" --assemble
done
cat /tmp/semantic-arkit-outputs/{development,calibration,test}.jsonl > rebuilt-visits.jsonl
python evaluate.py rebuilt-visits.jsonl --out rebuilt
```

The expected SHA-256 of the combined 194-visit file is `46bc11e4c9cd0652211a0ece88f67c1a859bb9b49bb9107a770f2fc68c7822c4`. The separate source-frame and geometry audits are described in `studies/mobile_view_risk/ARKIT_AUDIT.md`. Rebuilding raw inference can depend on the source archive version, device, torch/torchvision and numerical kernels. The registered input file permits a source-independent exact comparison downstream.

**Robot@Home.** José-Raúl Ruiz-Sarmiento, Cipriano Galindo and Javier González-Jiménez, *Robot@Home, a robotic dataset for semantic mapping of home environments*, IJRR 2017. We selected author-provided labelled observation packets from the physical four-camera mobile robot. The exact Zenodo deposit lists CC BY 4.0. Every included archive-level LICENSE in the file used by this study instead identifies GPLv3 and asks commercial users to contact the authors. The archive notice is retained at `notices/RobotAtHome-archive-LICENSE.txt`. This release distributes our coded categorical measurements. Retrieve residential imagery, masks and annotations directly from the authors under their terms. [Authors' project](https://mapir.isa.uma.es/robothome-dataset/) · [Data record for the exact archive](https://zenodo.org/records/3901564) · [Original paper](https://doi.org/10.1177/0278364917695640).

From `studies/robot_home_rgb`, the commands below reproduce the published categorical input files from an authorized local archive. `source.py` requests approximately 5.8 GB of compressed data, and the extracted tar requires approximately 17 GB. The program validates the authors' MD5 digest. The original archive's SHA-256 is `a1dac6726d4eaf7f315791e7d760cb0156f40601b165b2d4a65223494741dc54`.

```bash
python source.py /tmp/robot-home-local --workers 8
gzip -dc /tmp/robot-home-local/Robot@Home-dataset_labelled-rgbd-data_plain-text_all.tgz > /tmp/robot-home-local/observations.tar
python observations.py /tmp/robot-home-local/observations.tar /tmp/robot-home-local/native_index.json
for part in train test; do
    python vision.py "$part" /tmp/robot-home-local/observations.tar /tmp/robot-home-local/native_index.json "/tmp/robot-home-local/$part.jsonl" --device cuda:0
    python make_statistics.py "/tmp/robot-home-local/$part.jsonl" "/tmp/robot-home-local/${part}_statistics.jsonl"
    cmp "${part}_statistics.jsonl" "/tmp/robot-home-local/${part}_statistics.jsonl"
done
```

**Neural visual observers.** The pretrained Faster R-CNN ResNet-50 FPN V2 COCO V1 produces proposed boxes and confidence scores. Our learned observer additionally uses pooled ResNet-18 ImageNet-1K V1 features. The release distributes our fitted two-head models and PCA transformation. The two torchvision weight files and upstream training data remain with their providers. The Faster R-CNN weights used here have SHA-256 `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf`. The source-level learned experiment begins in `studies/learned_view_evidence`. Its `register.py`, `acquire.py`, `views.py` and `model.py` reconstruct the partitions, retrieve the original registered exposures, compute features and fit/output the two heads. See that study's protocol and reproduction instructions. [Torchvision Faster R-CNN](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html) · [Torchvision software license](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE).
