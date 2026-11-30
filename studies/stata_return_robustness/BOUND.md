# Why the bounds are conservative

Write the registered center of one disk in the nominal coordinates of a single beam as (q,b), its longitudinal and signed transverse components. Let d be the nominal distance from beam origin to center. Translating the origin by at most T and rotating heading by at most A moves these center coordinates in the beam frame by no more than E = T + 2d sin(A/2). If the job geometry inherits uncertainty from its initial anchor, add T + 2r sin(A/2) for a target placed at radius r. A conservative numerical cushion of one nanometre is added in nonzero perturbations. A single rigid transformation shared by sensor poses and target locations preserves all relative coordinates exactly.

For disk radius R and possible range displacement L, the distance between the physical endpoint and nominal disk center in beam coordinates changes by at most E+L. Thus endpoint distance at most R−E−L is a definite hit; any possible hit must have distance no greater than R+E+L. The nominal angular search includes all rays satisfying this wider bound, including the whole scan when it contains the origin.

For rays intersecting the disk, the far-side intersection is q′ + sqrt(R²−b′²). Set B_lo=max(0,abs(b)−E), B_hi=abs(b)+E. If B_lo>R the beam cannot cross. Otherwise the intersection, when present, lies between

    z_lo = q − E + sqrt(max(0,R²−B_hi²))
    z_hi = q + E + sqrt(R²−B_lo²).

Definite through support requires B_hi≤R, z_lo≥0, and measured range minus L at least z_hi plus the clearance margin. Possible through support requires z_hi≥0 and measured range plus L at least z_lo plus the margin. These tests bound the whole continuous family of translations and rotations. Treating transverse and longitudinal errors separately introduces conservatism; correlated motion of different beams can only reduce the set of possibilities. The recorded validity mask, scan time, height and calibration remain fixed.

A scan is definitively surface-supported if its guaranteed hit count reaches threshold. It is definitively clear if it has no possible hit and enough definite through beams. For *possible* surface, enough possible hits is necessary. For possible clear, no definite hit and enough possible through beams are necessary. These upper tests may count combinations impossible under a single rigid pose, making the proof conservative.

Prospective fields take the first supported receipt. A temporally continuous definite run yields a witness for its value in every permitted registration. If even an overapproximation of possible support for the opposite value cannot produce an earlier receipt, then all registrations must assign the same first value. This argument allows a common rigid bias over a phase, independent scan or beam offsets, and any temporal dependence inside the envelope. A second, stricter-in-time but different check requires every scan between the *original* pair of confirming timestamps to stay definitively supporting in each phase. Neither certificate implies a latent change in the disk's contents.
