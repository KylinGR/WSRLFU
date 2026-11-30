# Two field and simulation follow-ups

Apply these new files atop WSRLFU patrol-v5.0.0, commit 7ac367d2e1afa92b296c3e085d1049d3610f5658. All default commands below operate offline in a temporary directory. Run them from the repository root with Python 3.10+, NumPy 1.26.4 and SciPy 1.15.3. Pillow is needed to remeasure original images. SHA256SUMS-R18-FIELD covers the new files. Native-part sizes and hashes are under studies/logged_receipt_learning/native_parts.json. [Base release](https://github.com/KylinGR/WSRLFU/releases/tag/patrol-v5.0.0).

## Real ANYmal survey archive

    python reproduce_grandtour_archives.py

This reconstructs all 2,904 decisions and individual service outcomes for seven access strategies on 37 recorded deployments, compares every field job with the v5 independent record, recomputes clustered effects and checks generic integer-program certificates. It then recomputes four location-exclusion refits and all 240 warm-inventory/method settings. The last check excludes same-day and future archives for each of the 37 original deployments. No additional raw attachment is needed. studies/grandtour_model_audits/REPORT.md gives supported and missing records, negative controls and measured local times. SOURCES.md gives the first-party archive, terms and complete optional raw commands. Derived GrandTour data are CC BY-SA 4.0 and attributed to ETH Zürich RSL and the authors. The survey and command streams remain in the publisher's registry. Upstream compressed-byte accounting is reproduced from the actual recorded native lengths. Runtime is specific to a machine.

## Fixed-optics virtual Go2 patrol

    python reproduce_logged_receipts.py

This independently checks the 14 policy tables on 576 test worlds (144 layouts), every service/time/camera count and the registered paired intervals. Two isolated refits are available with the matching official pomdp_py 1.3.5.1 package. On Linux CPython 3.10 the v5 checkout contains both dependency wheels, installable offline into the target environment before running:

    python -m pip install --no-deps --no-index studies/online_inspection_planner/vendor/tqdm*.whl studies/online_inspection_planner/vendor/pomdp_py*.whl
    python reproduce_logged_receipts.py --refit

For the 5,184 complete native integrations, place the six ZIP files in a directory called PARTS and run:

    python reproduce_logged_receipts.py --refit --native PARTS

The command verifies every part and member hash, checks 16,953 purchased pixel arrays, compares 576 actual online trajectories with their independently collected branch, and reproduces the original full assessment. The six independent parts (439,687,737 bytes total) contain only custom-simulated raw RGB (PNG), outcomes/camera provenance (JSON) and motor/elevator traces (NPZ). The native checker needs NumPy, SciPy and Pillow, approximately 0.6 GB writable temporary space, and no rendering device. It works without --refit or the solver. Original physical-render regeneration requires the v5 Go2 MuJoCo/ONNX environment, original upstream model assets, and a disposable checkout. See the earlier BELIEF_REPRODUCE.md, studies/rgb_alias_patrol/PUBLIC.md and the fixed source hashes in studies/logged_receipt_learning/design_lock.json. The optional archived remeasurement uses original pixels independently of graphics-driver variation; a freshly simulated bitstream may depend on that driver. No CAD models, policy weights, real RGB or third-party code accompany these six attachments.

In a new working copy with all v5 native dependencies installed, collect.py logged and collect.py full execute the frozen training schedule once per assigned route before any test directory exists. The shipped fitted policy/evaluation lock permits collect.py test on a new destination. The original scripts include checks against running training path acquisition after testing and refuse to refit if a test directory or an evaluation lock already exists. All unpurchased training branches remain missing.

## 中文使用说明

把这些新增文件放在 patrol-v5.0.0 固定版本根目录。两个默认入口不联网，也不会改写原件。实物 ANYmal 部分运行 python reproduce_grandtour_archives.py，重算 37 段现场巡检、2,904 张预约工单、四个剔除地点的变化，不同历史标签缓存量，以及每条路线只可查前一日及更早档案的对照。它只在既有真实轨迹选择传感时间。最多一次读取的模拟机器狗部分运行 python reproduce_logged_receipts.py，检查 576 个测试世界的有据签收、买图、运行耗时与配对区间。该部分使用两层仓库的 MuJoCo 原生图像，未使用实物巡检照片。

安装 v5 的两个求解器依赖后，以 --refit 从各组实际取得的独立训练表重新拟合。将六个原生附件放在同一目录，传入 --native 目录即可逐个校验并重算全部像素与电梯运动，可与 --refit 同时使用。历史校准数据的来源、署名、CC BY-SA 4.0 条款和原始数据重建入口见 studies/grandtour_model_audits/SOURCES.md。两项研究的样本数、失败和限制分别列在各自 REPORT.md。
