# Sampling geometry on frozen PHerc. 1447 texture patches

This diagnostic asks how a local stack changes when its coordinates are mapped into the remounted scan. It uses no CT intensities, image scores or ink labels. Its operational flags do not remove or downweight sites. A rigid map to the wrong place would pass these checks.

## Positions and units

Use the same [1,536 fixed mesh locations](https://github.com/NicholasWierenga/vesuvius-remount-1447/blob/b536af14114f92fdd0ae0af59dc9f5d690d797e5/texture-study/PROTOCOL.md) and [point arrays](https://github.com/NicholasWierenga/vesuvius-remount-1447/blob/b536af14114f92fdd0ae0af59dc9f5d690d797e5/texture-study/coordinates.py) as the original texture comparison. For each point in A the source basis is U along increasing mesh column, V along increasing row projected orthogonally to U, and N = U × V. A site is a 9 × 17 × 17 lattice in N,V,U order with one A voxel (8.640 µm) between neighboring positions. Each mapped arm must return native C coordinates in XYZ order and units of 8.139 µm. Convert ZYX API inputs and outputs at the adapter boundary. Do not include intermediate B coordinates among the C arms.

At each of the 7 × 15 × 15 interior positions, compute the central difference of destination XYZ along U, V and N using the two neighbors one index away, dividing by two. Denote these vectors by dU, dV and dN. Define L = dU × dV and D = L · dN.

- **Orientation.** With the verified right-handed source basis, D ≤ 0 indicates a collapsed or reversed sampled local frame. Negative and nonpositive counts are retained separately.
- **Depth-axis obliquity.** The angle in degrees between dN and the normal to the mapped U,V plane is atan2(‖L × dN‖, D). It ranges from 0° to 180°. A reflected depth direction remains visible.
- **Signed perpendicular spacing.** The depth step projected onto the oriented normal is 8.139 D / ‖L‖ µm. Report absolute percentage deviation from 8.640 µm using the signed step. A pure pitch conversion with rigid physical motion gives zero angle and zero spacing deviation.

The summary reports the median of the site medians and the 95th percentile of the site maxima for angle and absolute spacing deviation. Signed spacing is also reported as the median of site medians. It counts sites with any angle above 10°, any signed spacing outside 90–110% of nominal and any outside 80–120%. These are operational checks, without a claim of a validated tolerance. A vanishing tangent-plane normal makes both quantities undefined. Zero depth motion makes angle undefined and spacing zero if the tangent plane exists. The summary retains counts of undefined axes, nonpositive orientation and nonfinite coordinates. A metric's percentiles use sites with a complete set of defined values for that metric. Every site remains in the flag denominators.

There are 2,419,200 centered stencils per route. These neighboring measurements share samples. The six meshes also overlap. This analysis cannot certify continuous orientation between samples, detect all folds at the patch boundary or establish the correct sheet. Keep its statistics separate from the image comparison.

## Integration

The [NumPy helper](patch_geometry.py) stores only small per-site aggregate arrays while running. Its output is JSON-safe and contains route totals and per-mesh summaries. Call it on the full geometry before inspecting intensity validity or filtering observations.

~~~python
from patch_geometry import GeometryAudit

audit = GeometryAudit(src)
for rows, source_xyz, arms in batches:
    audit.update(rows, {"A": source_xyz, **arms})
report = audit.summary()
~~~

The source dictionary requires id, segment_idx, xyz, u, v, n. Rows are indexes into this frozen sample, distinct from original candidate IDs. Supply float64 arrays shaped (batch,9,17,17,3) for A and every arm, using identical arm names throughout the run. A batch of 12 matches the existing coordinate files. The verifier checks the fixed ID digest, six mesh groups, source frame handedness, source coordinates, unique rows and complete coverage. [Synthetic tests](test_patch_geometry.py) cover rigid pitch conversion, reflection, a localized reversal, obliquity, the two spacing cutoffs, invalid axes and input checks.

~~~sh
python -B -m unittest test_patch_geometry
~~~

Original study data and credit are described in [Remount 1447's data notice](https://github.com/NicholasWierenga/vesuvius-remount-1447/blob/b536af14114f92fdd0ae0af59dc9f5d690d797e5/DATA.md). An AI coding agent prepared this geometry check.
