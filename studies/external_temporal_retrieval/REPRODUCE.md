# Reproduce the temporal object retrieval interventions

We use the original 45 listed visible spatial-temporal retrieval requests in the STARBench task summary, on three simulated apartments, and 72 of its released tapes. Source distributions are the authors' STARBench and VirtualHome repositories and Box task/data ZIPs linked by their own download script. The experiments retain the original goal prefabs only in the scorer and evaluate acquired recorded viewpoints. The official endpoint requires a simulator-side successful pick of the task-specific instance. Neither reported observation metric is that endpoint. [Original paper](https://arxiv.org/abs/2511.14004) · [Official benchmark and data download script](https://github.com/ut-amrl/STARBench/blob/7a4c5a97f33e2c1f8d07c5265aa93dd7e342ebe6/scripts/download.sh) · [Native evaluator](https://github.com/ut-amrl/STARBench/blob/7a4c5a97f33e2c1f8d07c5265aa93dd7e342ebe6/starbench/eval_utils.py) · [Original simulator's sensing and pick services](https://github.com/ut-amrl/virtualhome/blob/c493f463d1e9691573b42ccdb4cff54b2a877c71/virtualhome/starbench/start_ros_service.py)

Python, NumPy and Pillow are required. Installing httpx enables pooled HTTP byte-range requests for source downloads. Run from this study directory. Choose a work directory with capacity for the selected source tapes and images. In HTTP mode the local ZIP catalogue is sparse; its logical size is 35.23 GB, while the catalogue itself requires about 42 MB of actual disk. The release has 280,817 ZIP entries. The 45-task archive's SHA-256 is 2ddfec263cbe7fce8c1fbe80bd708ac45e1fab3af5f09215615c80b07fd07fbf.

The one-command rebuild downloads the selected source, freezes both schedules, reruns the independent checks, and compares all seven aggregate files byte for byte. A package-only hash check takes no network or third-party libraries.

    python3 reproduce.py WORK --workers 8
    python3 reproduce.py --check-release

The equivalent individual commands begin with the graph-based study.

    python3 prepare.py WORK --workers 8
    python3 actor.py WORK WORK/plans.json.gz
    python3 score.py fetch WORK WORK/plans.json.gz --workers 8
    python3 score.py score WORK WORK/plans.json.gz --out WORK/recomputed.json
    python3 verify.py WORK WORK/plans.json.gz WORK/recomputed.json WORK/verified.json
    cmp results.json WORK/recomputed.json
    cmp verification.json WORK/verified.json

For the frozen realistic-caption comparison, run the following commands after prepare.py completes.

    python3 captions.py seal WORK WORK/caption-plans.json.gz
    python3 score.py fetch WORK WORK/caption-plans.json.gz --workers 8
    python3 captions.py score WORK WORK/caption-plans.json.gz --out WORK/caption-results.json
    python3 check_captions.py WORK WORK/caption-plans.json.gz WORK/caption-results.json WORK/verified-captions.json
    cmp caption_results.json WORK/caption-results.json
    cmp caption_verification.json WORK/verified-captions.json

To work offline with the full original ZIP, place the authors' original small task archive at WORK/tasks.zip and supply `--archive /path/to/starbench_data.zip` to prepare.py and each score.py fetch command. In either case ZIP member length and CRC are verified before use. A previously fetched member is reused only if it passes those same checks. Source data and local task-level decisions are kept in WORK; only our code, protocols and aggregate reports need redistribution.

An execution-tape name can reappear in prior dated memory. The actor is run once with these earlier observations and once with every copy removed before execution. Both share the same 45 original work orders. The label scorer runs only after the actors have sealed all candidate next camera poses. The temporal-only and class-only interfaces in this comparison do not exercise a live ROS route or physical grasp. The box archive's original RGB and instance masks are inspected on the views purchased by each policy. The optional real-time STAR service can be run separately from the authors' full instructions.


To recheck temporal ranges, reuse counts and every view projection directly from the source pose files, run the following after sealing both sets of requests.

    python3 audit_source.py WORK WORK/plans.json.gz WORK/caption-plans.json.gz WORK/source-audit.json
    cmp source_audit.json WORK/source-audit.json

The protocols and original actor/compiler hashes in the four research freeze files use repository-root paths. The downloader `prepare.py` subsequently gained pooled/retrying HTTP transport and explicit verification of the fixed task archive digest. The historical freeze records the original downloader. The release manifest records the files used by the commands above. Neither change alters an actor decision or the selected source images.

To recompute the post hoc identical-view crossover and check its output:

    python3 fixed_views.py WORK WORK/plans.json.gz WORK/caption-plans.json.gz WORK/matched-view-results.json
    cmp matched_view_results.json WORK/matched-view-results.json

A second implementation checks every crossover work-order assignment with an independently implemented mask decoder.

    python3 check_fixed.py WORK WORK/plans.json.gz WORK/caption-plans.json.gz WORK/matched-view-results.json WORK/matched-view-verification.json
    cmp matched_view_verification.json WORK/matched-view-verification.json
