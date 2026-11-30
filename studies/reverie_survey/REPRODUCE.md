# Two levels of reproduction

**Strictly offline.** The anonymous_jobs.npz table is our derived task representation. It contains only three four-category masks per training/testing job, anonymous house indices, training sample counts and the 5×5 inter-landmark distance matrix of each test job. It contains no images, objects' IDs, viewpoint IDs, upstream bounding boxes, questions or navigation graph. With Python 3, NumPy and SciPy, run:

    python3 studies/reverie_survey/offline.py --output /tmp/reverie-offline-audit.json

This rebuilds the training joint law byte-for-byte, replays all actions and reporting decisions with causal mask revelation, reproduces the intervals, and independently checks all 192 contingent schedules for every geometry against the planner. The minimal files are offline.py, evaluate.py, corpus.py, anonymous_jobs.npz, law.npy and results.json. The separate upstream-level claims about every actual annotated box require the second mode.

**From the source authors.** Download the fixed public research release from its authors and verify the archive hash. Existing access is sufficient for the metadata. The zip and author-derived RGB/3D data are not included in the deliverable. Keep the original source local. Then run from the study's parent repository:

    python3 studies/reverie_survey/prepare.py /tmp/reverie-meta --zip /tmp/reverie-official-v1.zip
    python3 studies/reverie_survey/corpus.py /tmp/reverie-meta
    python3 studies/reverie_survey/evaluate.py /tmp/reverie-meta
    python3 studies/reverie_survey/derived.py /tmp/reverie-meta
    python3 studies/reverie_survey/source_audit.py /tmp/reverie-meta

These commands rebuild the train-only category frequencies and model, original graph jobs, episode reports, travel distances and source-level semantic verification. Corpus and evaluator write their own outputs in the study folder. NumPy compressed archive bytes can include packaging metadata; compare the arrays rather than the outer zip byte order. The supplied freeze pins the source, code and train-only fit used for the reported runs. Upstream commit d136a307a72b48f66c20382e7b2755c7d012f6c6 was released by the REVERIE authors. The downloaded source zip has SHA-256 ae248eb40d284f22fc90c008440750bf2bc883aaad2979a8da75789580d1973a. The GitHub repository publishes its annotations for research. We identified no separate permission to repackage those source assets. Omit original source zip, extracted original files, and local episodes.json from distributed bundles.

Distributable study files are PROTOCOL.md, REPORT.md, REPRODUCE.md, corpus.py, evaluate.py, prepare.py, derived.py, offline.py, source_audit.py, freeze.json, fit.json, law.npy, anonymous_jobs.npz, results.json, offline_audit.json and source_audit.json. The two JSON audits contain derived aggregate counts. Derived public building split IDs in metadata allow verifying the canonical split. [Authors' repository](https://github.com/YuankaiQi/REVERIE/tree/d136a307a72b48f66c20382e7b2755c7d012f6c6)
