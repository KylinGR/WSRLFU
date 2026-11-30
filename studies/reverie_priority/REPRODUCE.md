# Rebuilding the priority transfer

**No network.** The compressed, anonymous input matrix stores a local building index, the two mandatory/terminal route distances, the three derived ground elevations and the three derived chair-presence bits for every registered station triple. It also stores candidate-band counts for excluded buildings. It contains no original question, image, mesh, original viewpoint identifier, bounding box, camera pose, graph or instance label. From the combined pack use:

    python3 studies/reverie_priority/offline.py --output /tmp/priority-ground-audit.json

This independently resolves the two priority orders in both directions using only disclosed inventory bits, reproduces all held-out and reused counts, returns, acquisition/route price thresholds, margins and simultaneously adjusted intervals, and explicitly checks the total cohort denominators.

**From author sources.** Use the neighboring REVERIE survey's prepare.py, source commit and checksum. The original source archive is intentionally kept outside the study deliverable. The original test split JSON is read inside the authors' zip exclusively for its scan-ID column. Then run:

    python3 studies/reverie_survey/prepare.py /tmp/reverie-meta --zip /tmp/reverie-official-v1.zip
    for cohort in train val_unseen test; do python3 studies/reverie_priority/run.py /tmp/reverie-meta --zip /tmp/reverie-official-v1.zip --split "$cohort"; done
    python3 studies/reverie_priority/export.py /tmp/reverie-meta
    python3 studies/reverie_priority/source_audit.py /tmp/reverie-meta
    python3 studies/reverie_priority/offline.py --output /tmp/priority-ground-audit.json

Dependencies are Python 3, NumPy and SciPy. The original research release is pinned to d136a307a72b48f66c20382e7b2755c7d012f6c6; the source authors' zip has SHA-256 ae248eb40d284f22fc90c008440750bf2bc883aaad2979a8da75789580d1973a. The source audit recomputes the primary plateau bands using a separate connected-components traversal and monotone-chain hull algorithm, reconstructs graph distances by independent heap search, reparses authored per-viewpoint annotations and reruns the decision checks. The new prospectively locked protocol is identified by SHA-256 44f5d2ed904ae8b70aeb8863013b65ad70206e0c8ffd85b93dca7d25d6d70a3a. The parent paper and earlier studies were not changed by the scientific scripts.

The deliverable whitelist is PROTOCOL.md, REPORT.md, REPRODUCE.md, geometry.py, run.py, export.py, offline.py, source_audit.py, freeze.json, anonymous_inputs.npz, offline_audit.json, source_audit.json, train_results.json, val_unseen_results.json and test_results.json. The neighboring studies/reverie_survey/corpus.py and prepare.py are the only project dependencies. Omit the original ZIP, its extracted contents and the three per-job source-linked JSONs (train_jobs.json, val_unseen_jobs.json, test_jobs.json) from distribution. They can be rebuilt locally from the authors' release. [Official graph specification](https://github.com/peteanderson80/Matterport3DSimulator/blob/master/connectivity/README.md) · [Official REVERIE data release](https://github.com/YuankaiQi/REVERIE/tree/d136a307a72b48f66c20382e7b2755c7d012f6c6)
