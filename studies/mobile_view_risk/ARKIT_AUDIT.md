# Development RGB and reference-geometry verification

All 12 source-registered development visits supplied their three selected images. The frozen RGB processor reads original Apple low-resolution RGB, honors the visit's recorded sky direction, and preserves the maximum COCO class confidence and its associated XYXY box in upright coordinates. The target mapping is chair to COCO chair, sofa to COCO couch, and toilet to COCO toilet. Model weights and image transformations match the Robot@Home study except that upright direction comes from each ARKitScenes recording. These are handheld mobile-device observations from ARKitScenes. Inference runs offline. [Apple data and original software](https://github.com/apple/ARKitScenes) · [Torchvision model](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

The frozen visual weights have SHA-256 dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf. The frozen inference procedure has SHA-256 cc4e5fd879d5c8cfcfc4d29f7d9907607e2ef3edbad1ea911c01211ae27b746a. Concatenating development prediction files in registered visit order gives SHA-256 670f533fd38effae5a40a5c5b7eebe78f3c96851d167807c900da8b38ad49ef5. Across the 36 frames, the detector emitted boxes for chair on 22, couch on 10 and toilet on 9. The absence of a detector box encodes a zero observed score after the model's normal filtering.

The separate reference implementation loads the authors' original coordinate-frame, oriented-box and pixel-to-3D utilities at commit 474aaa83d7b1c9080619d8485de2d7c885c01fc5. It verifies each native downloaded member digest and evaluates the study's depth gates and enlarged cuboid membership using the authors' corner-defined basis. It obtains the potential field-of-view overlap by clipping 12 cuboid edges to the depth slab, then compares oriented reference rectangles computed using direct pixel endpoint algebra to rectangles of rotated pixel sets. It never imports the primary reference builder. [Original projection and labelled geometry](https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/threedod/benchmark_scripts/utils/tenFpsDataLoader.py)

All 132 native member digests and 108 development frame/class references matched. The latter comprise 10 positives, 97 negatives and one indeterminate. Every associated rectangle and potential-projection flag agreed. Differences from independent reconstruction were at most 7.11×10⁻¹⁵ m in 1,769,472 valid native depth points, with zero mismatches in 5,160,960 raw point–target-box containment comparisons. The largest registered image-to-pose timestamp difference was 0.524 ms. Thirty-five original class-matched object boxes appeared in the 12 visits, with 15 nonempty underlying depth-point rectangles before the primary protocol's margins and size tests.

Agreement establishes consistent use of the released camera and 3-D labels. The positive criterion measures registered depth evidence in a manually annotated cuboid. Occluders, unrelated surfaces inside a bounding cuboid, depth interpolation, and source labelling errors can affect it. It provides an operational reference for these frames, without manual pixel-level segmentation or independent verification of physical object identity.

With the original external source cache, pinned official repository and fitted visual weights available, run the following from the workspace.

```bash
OPENBLAS_NUM_THREADS=1 python studies/mobile_view_risk/vision.py --split development
OPENBLAS_NUM_THREADS=1 python studies/mobile_view_risk/reference_audit.py --official /tmp/semantic-arkit-official --split development
```

Developing and auditing the observer used the development partition only. The raw image archive, domestic imagery, object annotations and model weights stay with their original providers.
