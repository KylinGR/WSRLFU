# Reproducing the real mobile-robot evidence diagnosis

Run `python reproduce_headroom.py` at the repository root in Python 3.10+ with NumPy (tested with 1.26.4); this verifies the registered text and anonymized input digests and recomputes the result files in an isolated directory. The included sibling planner is the exact file in [the public v3 tag](https://github.com/KylinGR/WSRLFU/tree/patrol-v3.0.0). The numerical inputs have only symbolic grades, per-field reference validity flags, route distance and anonymous record/home cluster indices; proposal_bits.json adds the retained-candidate localization qualification bits. There are no photos, original boxes, poses, personal identifiers or household names in these statistical inputs. The original R15 camera rig and annotated sources are unchanged; all scientific conclusions pertain to the closed-loop choice over three archived camera fields.

For original-source checking, use the official [Robot@Home source archive](https://zenodo.org/records/3901564), with the full raw rebuild instructions in the public v3 study under `studies/active_vision_patrol/PUBLIC_REPRODUCTION.md`. In a writable source tree containing its generated private geometry registry and native held-out action logs, run the commands below. Let SOURCE_TAR refer to the uncompressed official labelled RGB-D tar. The previous selected camera registry is available from the v3 source-rebuild pipeline. Source references and the detector's pinned weights remain subject to their original distributors' terms.

    python freshness.py "$SOURCE_TAR"
    python verify.py --source-tar "$SOURCE_TAR"
    python proposal_test.py "$SOURCE_TAR" --device cuda:0
    python proposal_summary.py

The native tools import the previous study's registered camera model, geometry or independent source-mask reader. The default public numerical reproduction does not retrieve this sensitive information. The optional detector re-run is the same single-image Torchvision Faster R-CNN ResNet-50 FPN V2 COCO model, retaining its native confidence threshold of .05, NMS .5 and up to 100 post-NMS detections. The native program checks the exact top-chair score and localization against each original paid receipt before saving qualification bits.
