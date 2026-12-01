# Which world claims can a mobile robot leave open?

The Go2 is simulated. The HSR observations were recorded on a real mobile robot. They answer two different experimental questions. We intervene on archive timing and vehicle actions in the simulation. In the HSR experiment, a receipt from a purchased point cloud can change the next purchase and the robot's report on a fixed recorded route.

## Can a two-floor patrol leave a required lookup until later?

For each new delivery a simulated Go2 can buy a historical record before moving or wait until a lateral observation tells it whether the delivery is its job. A photograph from the correct physical window and the historical record are both required for an active order. In 12 held-out layouts, a fitted schedule-specific choice returned every active report at .75 reads per dispatch. Always reading early reached the same coverage at one read. Always deferring returned 62.5% of the active reports at .5 reads. On nine further layouts with 16 previously untested lead/delay pairs, a frozen 26.5-second margin chose the cheaper timing in 15 cases. Its extra early read at one schedule raised the cost. All 936 original physics branch records include the realized actions, elapsed time, motion checksums and qualifying camera outcomes. [Go2 work order, controls, and complete outcomes](studies/go2_scheduled_evidence/REPORT.md)

## Which reliability model licenses giving up an archive?

On the original two-floor Go2 benchmark, a single fully permissioned, rate-informed planner pays the same prices as every competitor and must obtain live evidence before it signs. Removing early versus late access reversed its relative cost in five prespecified sets of possible hidden floor-specific sensor mismatch rates. Removing the upper archive under delayed service cost .220 seconds-equivalent on the square set but zero on the disk, two tilted ellipses and a shared-rate line segment. Each coordinate retained marginal range [0,.5]. Independent dynamic programming checked 100 continuous fitted and held-out worst values, 50 lower bounds and 590 held-out panel comparisons. [Derivation, independent check and workstation timings](studies/curved_patrol_permissions/REPORT.md)

## Does a visual memory write change the next observation?

A real Toyota HSR supplies the recorded RGB-D point clouds. The reader sees the current contents of a support surface after a simulated paid archive request. We varied one earlier map write at a time while preserving that date's observations and signed answer. Among 70 such interventions, 22 changed the next first requested support and 13 changed the next target report. In 176 follow-up requests, the full-update reader verified 43 positions in 114 shared support reads. One closest-surface round verified 42 in 76 reads. The experiment identifies effects on future information acquisition and includes adverse effects of retaining an incorrect or unsupported visual cue. The physical path was fixed. A separate annotated standing-order task scores the cost of unresolved and delayed replies. [Source access, full controls and original publisher terms](README-HSR-READ-WRITE.md)

## Reproduce

From the repository root at tag patrol-v9.0.0, install the numerical dependencies and rerun the work from release inputs. Use a new, empty directory for each run.

    python3 -m pip install -r requirements.txt
    python3 reproduce_commitment.py patrol --work ./go2-results

The patrol command downloads a 2,140,729-byte simulation outcome archive attached to this tag, validates the SHA-256 of the archive and each of its 2,664 members, and reconstructs both simulated studies. Use mode scheduled or curved to run one. A previously downloaded archive can be supplied with --asset. Each run writes v9_verification.json. The numerical replay includes the registered native audit formulas and all outcomes. The --physics option additionally recomputes the actual robot paths and camera receipts for the 75 prespecified check cases and requires the full Go2 physics stack and licensed gait/vehicle assets. Only the observation-level replay needs the release ZIP. Original native acquisition commands and required upstream modules are in the study notes. [Native prerequisites](studies/priced_archive_patrol/REPRODUCE.md) · [Archive manifest](COMMITMENT_OBSERVATIONS.json)

For real HSR source reconstruction, the pipeline acquires the original ObChange archive and keeps raw clouds and individual derived observations in the requested local work directory.

    python3 -m pip install -r requirements-hsr-read-write.txt
    python3 reproduce_hsr_read_write.py verify
    python3 reproduce_hsr_read_write.py all --work ./hsr-results

The optional case figure reads the regenerated local observations and signed trace. Install matplotlib and use the following with the retained HSR work directory.

    python3 studies/hsr_committed_identity/case_figure.py ./hsr-results/visual ./hsr-results/closed/traces.json.gz ./baseball.pdf

Detailed results preserve all ties, errors and unadjudicated observations. [HSR experiment definitions](studies/hsr_closed_loop_reader/PROTOCOL.md) · [Visual identity controls](studies/hsr_committed_identity/REPORT.md) · [Standing follow-up cost](studies/hsr_followup_cost/REPORT.md) · [Previous public evidence and author-solver comparisons](ROBOT_EVIDENCE_AUDITS.md)
