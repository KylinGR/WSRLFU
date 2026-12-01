# Can a complete recent sensorimotor history resolve an older semantic fact?

A mobile robot follows the original trained recurrent search policy across actual recorded viewpoints. At time K it still knows the exact camera views from 1 through K, every movement between them, the requested object, its step count, and whether an instance detector proposed that object in the initial view. The unavailable fields are the initial camera identity and the single command used to enter the retained window. All candidates must reach that window autonomously under the same zero-state policy. After sealing the trajectories, we look up whether the old recorded frame actually carried a target-instance annotation.

| Retained native views | Eligible starts out of 4,584 room–target–camera starts | Groups with multiple origins | Groups with opposite old target visibility | Common physical move | Different next operation | Common unvisited move with all branches cycle-free |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (previous analysis) | 4,424 | 742 | 144 | 67 | 74 | 13 |
| 2 | 4,361 | 363 | 70 | 55 | 13 | 9 |
| 4 | 4,262 | 233 | 43 | 34 | 7 | 6 |
| 8 | 3,981 | 149 | 24 | 21 | 2 | 2 |
| 16 | 3,676 | 78 | 9 | 8 | 1 | 0 |

A common move changes the recorded camera view; it may rotate at the same acquisition station. The last column requires every compatible branch to have distinct frame IDs from the initial view onwards, the new view to be unvisited for every branch, and at least two distinct legal outgoing destinations. Among those 9, 6 and 2 classes at K=2,4,8, respectively 4, 4 and 1 include actual translation between acquisition stations within the retained window. The subsequent common command itself translates as well in 4, 2 and 0 classes. Common proposals or same-view operations account for the difference between the opposite-visibility total and the two main outcome columns.

The official 600-job subset uses the same complete set of compatible camera histories. At K=2/4/8/16, respectively 511/498/466/430 jobs remain eligible. Of these, 33/22/12/4 belong to groups with opposite old target visibility. The next operation is a shared genuine move in 29/18/9/3 official jobs and differs between allowed origins in 4/2/2/1 jobs. These are work-order incidences; two work orders can refer to the same physical camera history. The native graph has two test homes and four represented home–identity combinations.

## A route with eight identical recent views

In Home 010, a Coca-Cola glass bottle is annotated in source view 457 at original image coordinates [1409,604,1433,679]. It has no source box in view 459. The detector proposes that target in both old views. From one origin the actual greedy DRQN turns counterclockwise and from the other clockwise. They arrive at 458, then retain identical source inputs for 458, 434, 410, 411, 412, 413, 414 and 415. The first two retained commands are leftward translations across original camera stations 38, 36 and 34. Five further counterclockwise turns reach 415. Neither route revisits an old frame. Both choose the unvisited view 416 from five available successors. None of the eight retained frames has an original bottle annotation. “Absent” refers only to whether the requested target was annotated in that old image. The policy view is the author's released global and crop features, detector and movement inputs associated with each original camera frame.

At K=16, eight of the nine groups with opposing old visibility agree on a move, but all eight involve repetition somewhere before or on that move. The one group with entirely distinct previous frames gives different next operations. At every tested K, also retaining the missing first motion direction eliminates **all** groups with opposite old annotated visibility. Complete original odometry is therefore materially stronger on this graph. This experiment constrains what the specified recent history can decide about the past under the known source policy. It reports reachable witness classes in two recorded homes and does not estimate wireless savings or make an unrestricted appearance-recognition claim. [Original robot search task and data sources](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b)

## Reproduction

Use the released checkpoint, original physical features and the same environments described in the companion [recurrent-history instructions](../avd_recurrent_history/REPRODUCE.md). TF 2.15.1 CPU with NumPy and SciPy is used for the independent source check. Extract the native image_structs.mat for both held-out homes from the same publisher archive as the embeddings. POSES is their parent directory (it may be DATA if these MAT files were extracted alongside the features). CHECKPOINT_DIR is the directory containing the original .meta and .index files. Use a fresh writable OUT directory. The large unsealed arrays, feature tables, private route materializations and generated per-instance witness list stay in the working directory.

    tar -xzf "$AVD_ARCHIVE" -C "$WORK" ActiveVisionDataset/Home_010_1/image_structs.mat ActiveVisionDataset/Home_015_1/image_structs.mat
    "$PYTORCH" collect.py "$DATA" "$WEIGHTS_NPZ" "$OUT/routes.json.gz"
    python3 score.py "$OUT/routes.json.gz" "$DATA" "$WORK/ActiveVisionDataset" "$REPO" "$OUT/results.json" "$OUT/witnesses.json"
    "$PYGRAPH" verify.py "$DATA" "$REPO" "$CHECKPOINT_DIR" "$OUT/routes.json.gz" "$OUT/results.json" "$OUT/verification.json"
