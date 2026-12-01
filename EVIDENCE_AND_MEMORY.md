# When a previous observation can be left unresolved

These experiments ask which details of a world representation can be omitted while a mobile robot continues its current work and remains able to use later evidence. Each result specifies the action alternatives, the information available before deciding, and which omitted evidence can still be recovered.

## Paid timing feedback on a two-floor patrol

A simulated Go2 receives a scheduled delivery order. Buying an old camera record before crossing the floor reveals nothing about how long post-move service takes. Only a paid late call for an active delivery supplies a timing receipt. In controlled sequences built from 936 already integrated Go2 branches, each policy sees its own realized bill and observations. A fitted eight-step Bayesian learner achieves expected loss 40.076 on the original timing grid, close to the held-out model's 128-step optimum of 40.069. Restricting all jobs to use a fixed prior gives 40.366.

In nine other evaluation layouts, holding all native outcomes and marginal rates fixed while changing only the synthetic probability of a clock switch repriced the same permission. Keeping previous paid timing receipts saves .160 seconds-equivalent per mission at switch probability 1/32 and zero at 1/8. An oracle revealing the current service before dispatch still saves .993 relative to using the prior alone. The service sequences and prices are controlled inputs. The raw movement and optical outcomes are simulation outputs. [Exact conditions, bandit comparisons, new-grid failures and tariff sweep](studies/learning_patrol_deadlines/REPORT.md)

    python3 -m pip install -r requirements.txt
    python3 studies/learning_patrol_deadlines/reproduce.py --work ./learned-clock

At a fixed switch probability of 1/32 it is also possible to forget an accurate recent receipt on the fourth subsequent dispatch in the new layouts, while the original layouts allow erasure only from the twelfth. These are sufficient ages across the model’s remaining decision horizons.

This command checks every member of the v9 public Go2 outcomes archive and reruns all twelve learning/price results in a new work directory. For offline replay supply --asset followed by the local WSRLFU-v9-go2-outcomes.zip. It includes the binary-policy checks and independent verification of the original 936 paths.

## Partial appearance memory on real HSR observations

The controller can receive a quantized object appearance first, request the original when the remaining values could change the report, or permanently give up the original. At the nominal 80% operating point, an eight-bit preview and selective requests used 14,418 bytes compared to 40,344 for transmitting each full 77-number float64 representation once on those same histories, using the smaller of raw and zlib-compressed payloads. Five templates required reopening. A classic cell-only refiner used 14,099 bytes and nine full reads at eight bits. At four bits, the cell-only comparator used 35,708 bytes versus 20,257 with the residual bound. All reported identities, locations and evidence purchases matched the full-precision controller on these histories. Permanent removal at the same precision changed four report decisions and verified 42 follow-up positions instead of 43. Those are transferred appearance bytes. Keeping the fine records available for fallback required 61,066 bytes of descriptor storage in this configuration. Both the selective and permanent controllers purchased 114 recorded surfaces. When each window is transferred in a single compressed batch, the same comparison is 8,755 versus 36,532 descriptor bytes and storage is 50,051 versus 41,309 bytes. The separate native point-cloud payload was 1.041 GB. Historical descriptor transfer, fallback storage and current sensor purchases account for different resources. [Physical survey results and the additional ambiguity test](studies/hsr_partial_appearance/REPORT.md) · [Permanent-deletion protocol](studies/hsr_partial_appearance/PERMANENT.md) · [Quantization and transfer accounting](studies/hsr_partial_appearance/QUANTIZED.md) · [Write uncertainty across five rooms](studies/hsr_write_uncertainty/PROTOCOL.md)

    python3 -m pip install -r requirements-hsr-read-write.txt
    python3 reproduce_appearance_memory.py memory --work ./robot-memory

This restores the original TU Wien ObChange archive and rebuilds the v9 visual reader before testing partial and permanently compressed histories. The source can be supplied locally with --obchange-zip. To reuse a completed v9 reconstruction, pass --v9-hsr-work followed by its directory. The last independent bit-level witness check opens the original ObChange ZIP directly, so supply --obchange-zip as well for a fully offline run. The runner checks its trace hash and reconstructs the new scientific results from its original point clouds and held-out annotations. [Source and license](README-HSR-READ-WRITE.md)

## Pretrained optical control

The optional CUDA experiment renders three orthographic projections of the actual colored point-cloud group and extracts frozen DINOv2-small descriptors. The original reader verified 52 of 65 declarations at a matched signature budget. The frozen DINO exemplar and gallery both verified 30; an equal-weight fusion verified 49. This is a comparison of the declared representations on five recorded rooms. The robot did not take a new image to satisfy a counterfactual camera request. [Pretrained study and error controls](studies/hsr_pretrained_receipts/REPORT.md) · [Original frozen encoder](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)

    python3 reproduce_appearance_memory.py pretrained --v9-hsr-work ./robot-memory/hsr-source --work ./pretrained-control --encoder-python /path/to/cuda/python

The clean reference used CUDA PyTorch 2.6.0 and Transformers 4.52.4 for the encoder, with NumPy/SciPy in the scoring interpreter. The program downloads the model configuration and weights from the named upstream revision and checks their SHA-256. Alternatively pass --dino-weights followed by their directory. The optical-only mode records whether floating decision files agree exactly and requires agreement on all per-room and aggregate counts.

To test whether the learned appearance itself can be left unresolved, replace pretrained with learned in the preceding command. The transfer experiment covers the historical target and gallery embeddings on all 169 held-out requests. With eight bits per coefficient, the certificate reproduces every full fused decision at 676,685 versus 1,533,141 bytes of learned-feature transfer. Permanent erasure at the same precision changes four outputs and verifies 45 locations versus 49 for full fusion. It still uses the common classical representation. This test requires an exact reproduction of the five reference decision files from the optical control. [Registered learned-representation comparison](studies/hsr_learned_partial/PROTOCOL.md) · [All held-out results](studies/hsr_learned_partial/REPORT.md)

## Which book did the time-stamped request refer to?

On 45 published STARBench object-search requests spanning 72 recorded tours of three simulated homes, the request's date changed which object the robot proposed and which view it bought. A writer that required evidence from the requested date signed 18 correct and zero wrong historical identities. Reusing the last supported identity across dates produced 16 correct and 11 wrong. Both policies encountered the goal in ten current searches. When both saw the same three views chosen by the dated policy, the dated writer issued seven correct current reports and zero wrong, versus five correct and three wrong for the persistent writer. Under a date filter, a caption-based BM25 reader still issued six incorrect current reports. The data distinguish resolving the referent from merely retrieving a dated viewpoint. The endpoint here is a verified observation on an acquired recorded frame. Completion of STARBench's official task would additionally require a successful simulator pick. [Protocols, disjoint-tape control and results](studies/external_temporal_retrieval/REPORT.md) · [Original source acquisition](studies/external_temporal_retrieval/REPRODUCE.md)

    python3 -m pip install numpy Pillow httpx
    python3 studies/external_temporal_retrieval/reproduce.py ./star-observations --workers 8

The runner downloads and checks the required publisher archive members. It rebuilds the symbolic and caption-based actors, then compares seven result and audit files byte for byte. An existing full STARBench ZIP can be supplied with --archive.

## Does a different real camera heading recover a missing name?

In the Active Vision Dataset, every compared heading corresponds to a camera view captured in the room. The analysis uses the released Faster R-CNN outputs at those views, the authors’ 600 named tasks in unfamiliar homes and their verified instance boxes. Among 397 initially unresolved exploration requests, only the clockwise view recovered a verified report on two, only the counterclockwise view on one, and neither view on 394. On 197 initially unresolved approach requests the corresponding counts were two, three and 192. All 600 assigned objects occur somewhere in their respective scans. Treating the 594 initial misses as room-wide absence therefore makes 594 false claims in this target-present cohort. The replay adds no new motor trials. A separate coordinate audit reconstructs the turns from eight distinct source scans. [Held-out results, data coverage and geometric checks](studies/mobile_interventional_sources/REPORT.md) · [Source provenance](studies/mobile_interventional_sources/SOURCE_AUDIT.md)

    python3 studies/mobile_interventional_sources/reproduce.py all --work ./avd-viewpoints

The command downloads the original comparison archive (6.36 GB), pins the authors’ task repository, and checks the separate native geometry exports. A previously downloaded author archive or checked-out source repository can be supplied with --archive and --repo. The published code contains only the protocols, programs, source hashes and aggregate results.

The [local reconstruction hashes](MOBILE_EVIDENCE_CHECKS.json) record the outcomes rebuilt before publication. From the repository root, `sha256sum -c MOBILE_EVIDENCE_FILES.sha256` checks the new study package, its documentation and the recorded outcome hashes.
