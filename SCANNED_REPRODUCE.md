# Source requirements on patrols of reconstructed interiors

Clone the official `patrol-v5.0.0` tag, install NumPy and run:

```sh
python reproduce_scanned.py
```

This refits detector precision and the finite planning model on anonymized scenario-tree observations. At each step a policy can read only the feature at its paid prefix, then requests its next action. The program reconstructs every paired outcome from the issued citations, independently scored localization flags, paid motion and registered comparative procedure. The public numerical input contains class-score bins, localized-witness indicators, traveled distances and physical endpoint comparison bits. Original RGB, meshes, instance masks, bounding boxes and global scene poses remain with their official sources.

For raw-source reconstruction obtain the official Replica v1 release and the Habitat Replica configuration archive, and obtain the original Matterport authors' public example assets. Source URLs, release terms and frozen checkpoint are in `studies/scanned_inspection/SOURCES.md`. Use Habitat-Sim 0.3.3 headless with Python 3.9. Use a second environment with PyTorch 2.6.0, torchvision 0.21.0, NumPy 1.26 and CUDA. The detector communicates through a local Unix-domain socket. Directions are native turning and forward actions on the original navigable surface. The benchmark is simulation in scans of actual interiors. The named real buildings did not host new robot hardware runs.

The same command independently enumerates the full 40-prefix local horizon after verifying the prospective actions. The second file contains per-prefix source-presence and localization indicators, local travel costs and anonymous equality identifiers for repeated scans. A boolean witness is not a reconstructed mesh or a photograph. Exact grades, full versus partial service, route divergence and the action and perception ceilings can be checked without original camera imagery.

Replica colors and instance semantics were registered separately using the coordinate amendment. Source vertices, colors, triangle labels and navigation meshes remain unmodified in the original data. For each Replica scene run `canonicalize.py ORIGINAL_REPLICA_DIRECTORY PRIVATE_CORRECTED_DIRECTORY SCENE` locally before opening it in Habitat. Raw study coordinates and sources are explained in `studies/scanned_inspection/COORDINATES.md`. The independent technical checks use Embreex 4.4.0.post1, trimesh 5.2.2, NumPy 1.26.4 and Pillow 12.0.0; the numerical reproduction requires only NumPy.

After obtaining those original sources, the native workflow takes an unused output directory and the two Python interpreters:

```sh
python studies/scanned_inspection/native_reproduce.py \
  --replica /path/to/replica_v1 --hm3d /path/to/hm3d-examples \
  --work /tmp/new-scanned-patrol --habitat-python /path/to/habitat/bin/python \
  --detector-python /path/to/torch/bin/python --full-tree
```

The Habitat pipeline renders Replica’s measured vertex colors and the original HM3D visual textures on reconstructed surfaces. The terminal source audit uses separate per-face instance identities for Replica and authored instance textures for HM3D. A simulated navigation action respects the official navigation surface; it does not integrate a quadruped gait.

The optional source layout and pinned authors’ archives are described in [source setup](studies/scanned_inspection/source_setup.md).
