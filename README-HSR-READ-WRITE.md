# Reproduce the HSR read and write experiments

One command starts from the original Toyota HSR surveys and rebuilds three studies. The output includes a dynamic purchase controller, delayed semantic memory, and two previously frozen held-out-room thresholds. It retains all controls, failures and uncertain outcomes in the five-room cohort. All physical paths and source surveys were recorded by the dataset authors.

## Running the archive

Use CPython 3.10 on Linux. The reference run used 3.10.12 with the library versions in requirements-hsr-read-write.txt. Linux and a single writable local filesystem for the retained work directory allow the access audit to create temporary hard links. Allow at least 3 GiB across the publisher download and working files. The Python standard library verifies the included source before starting. curl is needed for automatic download.

    python3 -m pip install -r requirements-hsr-read-write.txt
    python3 reproduce_hsr_read_write.py verify
    python3 reproduce_hsr_read_write.py all --work ./reconstructed

For a local publisher archive, use the following command with an empty work directory.

    python3 reproduce_hsr_read_write.py all --obchange-zip /path/to/ObChange.zip --work ./reconstructed

The optional persistent download cache defaults to ~/.cache/wsrlfu-hsr. With --work omitted, intermediate files are temporary and the final verification is printed. The offline verify command checks the bundled source, reports and aggregate hashes and requires no numerical libraries or raw data. The all command regenerates all numerical results and local detailed traces and raises on any mismatch. Compressed trace hashes are reference hashes for the specified Linux/Python/zlib stack.

## Operations and outputs

1. Decode source object annotations for the earlier historical-card control. Rebuild current anonymous candidate masks, appearance cards, nested other-room calibration and strict scoring references with the original v8 visual reader. Check its aggregate file and the earlier annotation-assisted trace hashes. Only the threshold projection of the visual result is exposed in the policy source directory.
2. Rebuild the single-support source broker. Run eight action/memory policies at both cutoffs across eleven windows, and replay all seventy eligible single-write interventions. Each grant opens its original colored point cloud. This produces 176 unperturbed policy episodes and 70 perturbed episodes.
3. Use the same observation interface for five memory-write policies in the identity experiment. All 110 policy/window/cutoff sequences are generated. Fifty-five sequence controls must exactly match the preceding reader. Score all policy outputs after the sealed acquisition stages.
4. Regenerate compressed byte costs and the illustrative baseball case. Independently decode the source masks, score 680 outcome and intervention fields, and reconstruct the closed-loop trajectories with individual file access restrictions for all 246 episodes. The access audit compares all 3,685 grants and 6,519 decisions.
5. Run the annotation-assisted standing-order experiment on the same 31 unresolved dated requests in its frozen shared-access trace. Follow the published subsequent surveys through the recorded endpoint. Independently check the number of actual notifications, horizon censoring and heterogeneous per-ticket saving intervals. Its callback definition uses a publisher name on a paid surface and belongs to a different observation regime from the blind color reader.
6. Read reconstructed/verification.json for the combined pass result. Reconstructed aggregates and the detailed case are in reconstructed/closed, and the cross-date identity study outputs are in reconstructed/identity. Reconstructed standing-order aggregates are in reconstructed/followup. Detailed traces, reference masks, named individual work orders and raw RGB/XYZ values stay in the local working directory.

The three reports give their registered designs, individual cost specifications and full outcomes. [Closed-loop visual reader](studies/hsr_closed_loop_reader/REPORT.md) · [Cross-date identities](studies/hsr_committed_identity/REPORT.md) · [Standing-order follow-up](studies/hsr_followup_cost/REPORT.md)

## Source and attribution

Edith Langer (2022), *ObChange Dataset*, TU Wien Research Data Repository, DOI 10.48436/y3ggy-hxp10, CC BY 4.0. The calculations extract and transform original robot observations and annotations into local candidate points, visual matches and derived scores. The publisher archive contains 1,054,606,853 bytes. The publisher MD5 is 76b5f6e899fe30d2d7830507e6d05410 and the independently computed SHA-256 is f01f53be4b63dabf5986c15ce626079a20ec9fef00f44f1ac512098dcbad7346. [Publisher record](https://doi.org/10.48436/y3ggy-hxp10) · [Dataset paper](https://doi.org/10.3389/frobt.2022.828732) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The small prerequisite code files and registration texts in studies/hsr_visual_witness, studies/obchange_reopened_positions and studies/hsr_semantic_memory are byte-identical to the authors' public v8 repository at revision 9961689924c682334478d9d57edd1cade2816098. V8_PREREQUISITES.sha256 lists the specific files. The new study directories, their registered designs, their aggregate outputs and the root entry point complete the standalone reproduction. [Public v8 source](https://github.com/KylinGR/WSRLFU/tree/9961689924c682334478d9d57edd1cade2816098)
