# The original AVD split and calibration unit

The frozen protocol referred to 14 “training homes.” These are 14 complete author scan IDs from 12 distinct physical homes. The gallery contains at most one labeled historical template per scan and identity. Training calibration excludes the current scan ID. The other scan in homes 004 and 014 may therefore supply a gallery record. All scans from both held-out test homes are excluded when fitting both thresholds and product-quantizer codebooks.

| Purpose | Official scan IDs |
|---|---|
| Training, 675 original starts | Home_001_1, Home_002_1, Home_003_1, Home_004_1, Home_004_2, Home_005_1, Home_006_1, Home_007_1, Home_008_1, Home_011_1, Home_013_1, Home_014_1, Home_014_2, Home_016_1 |
| Unfamiliar-home evaluation, 400 exploration and 200 approach starts | Home_010_1, Home_015_1 |

We verified these identities against the original [training and test catalogs](https://github.com/JanFabianSchmid/RL_for_AVOS/tree/86f684643cab23337d3aca5deb6e164fae52c63b/test_setups). They can also be reconstructed from the downloaded official comparator:

```python
import csv
from pathlib import Path

splits = Path("RL_for_AVOS/test_setups")
for name in ("training_set", "exploration_familiar_objects_unfamiliar_scenes",
             "approaching_familiar_objects_unfamiliar_scenes"):
    with (splits / name).open() as handle:
        rows = list(csv.reader(handle))
    scans = sorted({row[0] for row in rows})
    homes = {scan.rsplit("_", 1)[0] for scan in scans}
    print(name, len(rows), len(scans), len(homes), scans)
```

The released F1, target precision and tracking cutoffs, routes, signed boxes, costs, witness counts and timings all correspond to the implemented **leave-one-scan-out training calibration**. The held-out-home test split is independent at the physical-home level. Identical scans, repeated tasks and time measurements on one host do not add independent physical homes.
