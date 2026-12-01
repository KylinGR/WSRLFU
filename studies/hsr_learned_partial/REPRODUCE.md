# Reproduce the DINOv2 transfer

In the release, preserve the sibling study directories hsr_visual_witness, hsr_pretrained_receipts and hsr_learned_partial. Starting from the parent package's HSR visual export and pretrained DINOv2 receipts, run from this study directory:

    python3 reproduce.py --visual VISUAL --encoded ENCODED --out FRESH
    python3 reproduce.py --check-release

The first command uses NumPy and the sibling scoring code, rechecks the original per-room hashes, rebuilds all scores and repeats the grant and signed-geometry audits in a separate pass. It compares both aggregate JSONs byte for byte. The second checks only package hashes using the Python standard library. VISUAL must contain dispatch, evaluation, candidates and library from the referenced native ObChange visual study. ENCODED must contain cards, proposals, and seals from the pretrained study. No new visual network call is made by the decision-certificate replay.

To generate ENCODED after generating VISUAL using the parent HSR visual-export entry point, use the original pretrained sibling study. Download the DINOv2-small weights from the public model card into WEIGHTS and use the parent study's encoder environment with CUDA, PyTorch and Transformers. Then run these commands in the original pretrained study directory:

    python3 encode.py proposals VISUAL WEIGHTS ENCODED
    python3 encode.py cards VISUAL WEIGHTS ENCODED
    OPENBLAS_NUM_THREADS=1 python3 compare.py seal VISUAL ENCODED ENCODED/seals

The original encoder model, independently obtained source data and core evaluation commitments retain their corresponding licenses. No original images, embeddings, raw targets, model weights or per-query room identifiers are included in this study's report or release payload. The implementation freeze predates a numerical conditioning improvement to the nearly zero sphere-center branch and an interface change that prevents coarse-only actors from holding a fine-store callback or receiving an evaluator answer. Both changes reproduced all originally computed aggregate results byte for byte. The release checksum identifies final public code.
