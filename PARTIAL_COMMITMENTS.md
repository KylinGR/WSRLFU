# A robot can know where to look before it knows what it saw

A compact memory can leave several interpretations open. A robot may still report a surface or move to a new viewpoint if every interpretation supports that same decision. The release includes field-specific reports on repeated Toyota HSR scans, object searches over recorded mobile camera views, and two-floor robot-dog patrols in simulation. [Manuscript](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v11.0.0)

| Experiment | What moves or changes | Evidence and limitations |
|---|---|---|
| Repeated HSR surveys | Choosing a search surface on one visit changes which point cloud the reader can see on the next | Identical two-bit color memories yield 25 verified surface reports under fieldwise commitment versus 13 under whole-output abstention over 176 follow-up object-dates. Recorded scans support alternative purchase orders. An alternate RGB assignment proves a distinction the stored bytes cannot recover. [HSR report](studies/hsr_partial_commitments/REPORT.md) |
| Learned patrol memory | A DINOv2 reader updates archived appearances and selects later surface acquisitions | The upstream representation is recomputed from the published HSR point-cloud scans. The score includes unsupported declarations and unresolved visits as well as correct reports. [Learned writes, held-out measurements and controls](studies/hsr_learned_patrol/REPORT.md) |
| 600 held-out-home AVD searches | A local controller chooses each successive camera pose in an author-supplied graph of physically recorded views | On the same real views and learned proposals, four-bit action certification buys 1,288 fine lookups versus 2,346 for certifying the search-or-track tier first. Every move and report agrees with the full reader. [Primary report](studies/avd_learned_search/REPORT.md) |
| 1,930 unfamiliar-object and 2,250 familiar-control searches | Five target identities absent from controller calibration receive examples from other physical homes | At a common signing budget of 437 unfamiliar dispatches, references plus named proposals find 412 correct boxes, the named detector scores 365, and the anonymized proposals with references score 277. A selective eight-bit history preserves all reference routes, using 22.90 MB versus 77.25 MB. The archived detector already knows these identities. [Enrollment, fixed-coverage analysis and adverse controls](studies/avd_novel_dispatch/REPORT.md) |
| Reversible quantization and deployed link cost | Official trained FAISS product-quantization codes, scalar codes and full vectors choose the same or different successors depending on the method | Shorter payloads can require extra requests or additional CPU time. Traffic distinguishes fresh versus shared caches. A separate two-process loopback experiment sends and decodes the actual response bytes under controlled bandwidth and delay. [FAISS results](studies/avd_faiss_comparison/REPORT.md) · [TCP time and protocol](studies/avd_link_transport/REPORT.md) |
| Two-floor quadruped | A simulated Go2 can turn its camera on the upper floor or ride the lift back for a close observation | The publisher-provided quadruped and learned gait are integrated in MuJoCo. The release includes 768 original work orders across four optical conditions and 192 freshly integrated current-first controls. RGB bytes, timestamps, body poses, motion returns and status are checked. [Matched work-order analysis](studies/go2_semantic_aliases/PROTOCOL.md) · [Control](studies/go2_semantic_aliases/CURRENT_FIRST.md) |

## Reproduce the results

Use a new work directory for each command. Python 3.10, NumPy 1.26.4, SciPy, Pillow and GNU tar were used for the numerical studies. The native FAISS comparison and the DINOv2 feature encoder have separate dependency pins. Applications can reuse upstream downloads and already verified features using the flags below. The release ships the first-party Go2 sensor records separately and links to the original archives for real captured scenes.

First check the added code and numerical records locally with `sha256sum -c PARTIAL_COMMITMENT_FILES.sha256`. Each command then reconstructs scientific outputs from the underlying observations.

```sh
python3 studies/go2_semantic_aliases/reproduce.py --work /tmp/wsrlfu-go2-alias
python3 reproduce_partial_patrol.py fields --work /tmp/wsrlfu-hsr-fields
python3 studies/avd_learned_search/reproduce.py --work /tmp/wsrlfu-avd-search
python3 studies/avd_novel_dispatch/reproduce.py --work /tmp/wsrlfu-avd-objects --prior /tmp/wsrlfu-avd-search
```

- The Go2 entry checks and restores the two independently generated source archives. `--base-asset FILE --current-asset FILE` uses copies previously downloaded from the v4 and v11 releases. A fresh physics run uses MuJoCo, the original gait and robot meshes. [Go2 setup](ONBOARD_REPRODUCE.md)
- The HSR `fields` command rebuilds the earlier v10 RGB memory and then the new field-specific trajectories, including the physical endpoint and 8-bit-RGB realizability checks. `controls` adds the tighter certificate and limited-read comparisons. `learned` builds the DINOv2 features and learned trajectory. `all` shares the scans and encodings across these experiments. Use `--obchange-zip FILE` to reuse the original ObChange download, or `--v10-work DIR` to reuse completed and verified v10 HSR outputs. For `learned` and `all`, use a compatible encoder executable and the original weights, e.g. `--encoder-python /path/to/torch/bin/python --dino-weights /data/dinov2-small`. Add `--remeasure-host` to run fresh HSR timing samples. [Original source and exact versions](studies/hsr_pretrained_receipts/REPORT.md) · [HSR experiment commands](studies/hsr_partial_commitments/REPRODUCE.md)
- Each AVD command initially checks or downloads the original 6.36 GB author archive and pinned task definitions. The two commands can share `--archive FILE --repo DIR --native DIR`. The second command uses the original learned calibration and then independently constructs cross-home enrollment for the new dispatches. Raw features, images, gallery items, compressed visual packets and video are regenerated locally. [Original held-out homes](studies/avd_learned_search/REPRODUCE.md) · [Unfamiliar dispatches](studies/avd_novel_dispatch/REPORT.md)
- The FAISS CLI below refits four PQ dictionaries and reconstructs both packet schedules. Follow the companion timing protocol to remeasure the TCP configuration. Wall clocks vary with host, cache state and link settings. [FAISS environment and CPU timing](studies/avd_faiss_comparison/REPRODUCE.md) · [TCP measurement](studies/avd_link_transport/REPRODUCE.md)

```sh
python3.10 -m venv /tmp/wsrlfu-pq-env
/tmp/wsrlfu-pq-env/bin/pip install 'numpy==1.26.4' 'faiss-cpu==1.12.0'
/tmp/wsrlfu-pq-env/bin/python studies/avd_faiss_comparison/reproduce.py --work /tmp/wsrlfu-pq --prior /tmp/wsrlfu-avd-search
```
