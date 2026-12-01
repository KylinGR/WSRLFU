# Reproduce the external active-viewpoint audit

Start in this study directory. The release includes our experiment, counts, protocols, and the manifest projection containing only official identifiers and versions. Upstream meshes, labels, images, controlled observations and episode rows are acquired or generated in your work directory. The author release [describes its upstream dataset terms](https://github.com/seanhlewis/safevantage/blob/9f508a1f6c360a0f5f7b00bc5abbb30492954e13/data/README.md).

```sh
python3 reproduce.py --check-release
python3 reproduce.py --only-published --work /tmp/safevantage-source-audit
```

The MuJoCo control ran under CPython 3.10 on Linux. Install the dependencies before running the complete study. The launcher clones the pinned SafeVantage and MolmoSpaces code and uses the publisher's original official THOR resource hosts. The clean run downloads several GB as compressed geometry collections. It saves the geometry needed by these eight houses. Source downloads require internet.

```sh
python3.10 -m venv /tmp/safevantage-env
. /tmp/safevantage-env/bin/activate
pip install 'numpy==2.2.6' 'scipy==1.15.3' 'scikit-image==0.25.2' 'mujoco==3.17.0' 'Pillow>=11,<13' 'zstandard==0.25.0' 'molmospaces-resources==0.0.2' compress-json 'packaging~=26.2' 'tqdm>=4.65' 'pydantic>=2,<3' tyro
python reproduce.py --work /tmp/safevantage-full --workers 4
```

If you already have the source cache, use the same entry point with `--repo SAFE_CHECKOUT --molmo MOLMO_CHECKOUT --assets ORIGINAL_ASSET_ROOT --train-xml TRAIN_XML_ROOT --original ORIGINAL_TRAINING_VOCABULARY_JSON`. Each asset or XML root is the parent of `scenes`. The author renderer receives the unchanged XML, room meshes, textures and occupancy map. The acquisition callback verifies their presence. Workers are independent scene processes. This mode uses the controlled sensor's own raycasts without offscreen RGB-D output or a Unity dependency.

The official source revisions are SafeVantage `9f508a1f6c360a0f5f7b00bc5abbb30492954e13` and MolmoSpaces `1320b266d2b47aaa81c5f7a419cb9d3474e6994d`. To regenerate the official split independently, follow the author's [scene-manifest instructions](https://github.com/seanhlewis/safevantage/blob/9f508a1f6c360a0f5f7b00bc5abbb30492954e13/docs/REPRODUCE.md). Our `selection.json` keeps every training row and the first eight test rows in their original order. ProcTHOR training package version is `20251122_with_occupancy`, test is `20251121_with_occupancy` and object meshes are the publisher's `thor/20251117` version.

The published-table calculation runs first. The remaining stages fetch source files, reindex all original training bodies with both official name functions, compile both renderer arms, execute all four native policies, apply the unchanged archived outcome model and eight-action final head, intervene on old camera orientation, and check the results independently. Every actual benchmark anchor must match all its recorded future actions, geodesic total and final calibrated answer. The two simulation-based reports in `pilot_results.json` and `intervention_results.json`, the released-table reconstruction and the training-name audit are compared with their frozen outputs. Per-episode files and counterfactual records remain local.

`history_intervention.sha256` is relative to this study directory. The two other registered protocol hashes retain their original paths relative to the repository root. The portable `release.sha256` checks every study file from this directory.
