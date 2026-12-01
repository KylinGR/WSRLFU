# Restore and check the paired native Go2 records

The original work-order runs come from the v4 Go2 RGB-shift experiment. The second controller uses a distinct native MuJoCo integration under the 192 normal-light assignments. The R23 source manifest lists the current-first asset SHA-256 and size. Use a repository checkout containing this study and the older Go2 RGB shift sources and frozen visual threshold. The scorer uses Python, NumPy, Pillow and SciPy. Re-scoring a previously integrated trajectory requires no GPU or MuJoCo runtime.

    python3 studies/go2_semantic_aliases/reproduce.py --work /tmp/wsrlfu-go2-alias
    python3 studies/go2_semantic_aliases/independent_check.py /tmp/wsrlfu-go2-alias/original/test_raw /tmp/wsrlfu-go2-alias/current /tmp/wsrlfu-go2-alias/independent_verification.json
    cmp /tmp/wsrlfu-go2-alias/independent_verification.json studies/go2_semantic_aliases/independent_verification.json

Use a new empty work directory. The release helper fetches the v4 source image/trajectory asset and the v11 current-first archive when available. For local input before publication, or to reuse existing original archives, pass `--base-asset PATH --current-asset PATH`. The current-first archive is go2-current-first-native.zip, 5,962,918 bytes, SHA-256 5893ca98fb343c277d071549cc4838c69b36c652f522dfb64e9a674f4daaa127. Its 192 individually completed event logs and 480 native RGB images are verified before comparison. Mesh-derived pixel counts originate in the rendering pass when those native missions were integrated. The archived old run additionally contains dense 24-component trajectory samples. [New native asset manifest](native_asset.json)

For an optional fresh motor integration, use the MuJoCo/EGL and ONNX-runtime environment described in the predecessor study, including the downloaded public Go2 gait/robot assets in their prescribed locations. Run the following with a fresh folder, then compare the resulting event records and reacquired images. Exact pixels can be sensitive to the graphics implementation. The primary comparison refers to the sealed source images. [Predecessor environment](../go2_rgb_shift/REPRODUCE.md)

    MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python3 studies/go2_semantic_aliases/current_first.py /tmp/wsrlfu-go2-current-motor --workers 4
    python3 studies/go2_semantic_aliases/comparative.py /tmp/wsrlfu-go2-alias/original/test_raw /tmp/wsrlfu-go2-current-motor /tmp/wsrlfu-go2-alias/results.json /tmp/wsrlfu-go2-alias/current_first_fresh.json
