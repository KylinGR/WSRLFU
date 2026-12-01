# A real Spot revisits a lower landing after two stair ascents

The M3ED Spot indoor stair recording provides a natural illustrative case of geometric evidence becoming unavailable upstairs and being recovered at the original lower location. RGB camera frames show the same stairs on the early and both returned views. At the top, the camera faces the doors and windows of an upper-level interior. The registered positions and raw scans are aligned in a continuous 100-second recording. The study does not identify numbered floors or demonstrate that a robot chose to retrace this path in order to answer a query.

The sequence was selected after screening the pose records of M3ED's stairs, stairwell and building_loop sequences. Stairs contains two upper/lower cycles. Stairwell rises about 9.64 m and does not return to the start. Building_loop returns near the origin but has only a 0.34 m height range. The source authors independently say that the stairwell sequence does not return to the starting pose. Only stairs was examined for actual cross-level reacquisition. Its whole trajectory has 1,003 LiDAR pose samples, so its many timepoints and subregions do not constitute independent missions.

| Actual acquisition | Time from start | Height above lower reference | Reference agrees | Unknown | Reference disagrees |
|---|---:|---:|---:|---:|---:|
| Early lower location | 3.10 s | 0.00 m | 27 | 1 | 0 |
| First upper visit | 22.50 s | +3.66 m | 14 | 12 | 2 |
| First return | 54.00 s | −0.03 m | 26 | 2 | 0 |
| Second upper visit | 71.60 s | +4.01 m | 4 | 24 | 0 |
| Second return | 88.30 s | −0.02 m | 25 | 1 | 2 |

The same 36 fixed spherical lower-place probes were examined at each stage; 28 of these had a known, agreeing dual-reference label (10 surface-supported, 18 open). Each reference and each later stage uses a distinct measured native Ouster sweep. “Open” requires rays through the registered inner volume ending beyond the far boundary. Fourteen probes were still in agreement at the first upper viewpoint and four at the second. Merely leaving the lower area does not automatically erase the ability to measure every lower feature.

Among the 12 probes that were measured in agreement at the lower start but became unknown at the first upper view, 10 were re-confirmed on the actual first return, and two remained unknown. Among the 23 with the same early/unknown pattern at the second upper view, 20 were re-confirmed on the second return, one remained unknown, and two disagreed with the older reference. The two returns came within 0.92 and 0.96 m of the same lower reference. The upper viewpoints occupy different points in the elevated area. No pooled success fraction or confidence interval is appropriate for these overlapping probes and two trips on a single trajectory.

The published FasterLIO utility associates a pose with the nearest Ouster sweep **end**, and the maximum absolute discrepancy in the seven chosen primary frames was 0.757 ms. The closest RGB timestamp is within 13.223 ms. Using the adjacent sweep whose *start* is nearest to the same pose gave 10/12 and 21/24 recoveries, respectively. Native range beams are transformed by the single matched pose per sweep; no survey-accurate map or per-beam deskew is claimed. A post-design native point-plane check found near-horizontal local surfaces beneath all five event viewpoints. The two sampled upper surfaces were at different positions and heights. The source's actual stair imagery and elevation plateau are stronger evidence than the indoor label or an isolated vertical extreme alone.

The direct motor-control intervention and comparison of counterfactual task schedules belong to the controlled simulator. This natural recording establishes only the existence of departure, loss of measurable evidence, and subsequent measured reacquisition across a stair traversal. Unseen intermediate stations and alternative routes prevent estimating the minimum required travel or proving that a return was unavoidable.

Sources: [M3ED public sequence table](https://m3ed.io/sequences/#indoor), [M3ED pose-construction utility](https://github.com/daniilidis-group/m3ed/blob/main/build_system/lidar_depth/util.py), [dataset publication and CC BY-SA 4.0 attribution](https://openaccess.thecvf.com/content/CVPR2023W/EventVision/papers/Chaney_M3ED_Multi-Robot_Multi-Sensor_Multi-Environment_Event_Dataset_CVPRW_2023_paper.pdf).
