# Surface study checks

Run `python -m pytest -q surfaces/qa` from `pherc841/` for the synthetic tests. They compare the bootstrap with explicit row replication, test a generated 97-row panel, and exercise coordinate and interpolation edge cases without reading scan images. The allocation and overlap findings below come from a separate audit of the study records. The tests alone cannot reproduce those checks.

## Geometry and support

The original panel had 97 sites across three meshes and 33 occupied 256-voxel survey cubes. Reconstructing the sampling order and local frames recovered all 97 sites. Each used one distinct full survey block and one distinct full fine block. All 194 blocks had the surface role. All eight trilinear neighbors fit inside the assigned blocks for the survey samples, both nonlinear controls, the official affine control and the complete official reference lag search. This establishes geometric availability. Positive intensity, contrast and candidate support require separate checks.

Coordinates are XYZ voxel centers. Volumes are indexed ZYX. Convert full fine coordinates to level 2 with `(F0 + 0.5) / 4 - 0.5`. A negative fine depth can be a mapped position outside the scan. Preserve it separately from missing vertices and reject unsupported samples. The stricter positive-support analysis requires every tap of nonzero interpolation weight to have positive intensity. An interpolated value above zero alone cannot establish that condition.

Keep attempted sites and each method's eligibility counts alongside paired scores. Compare methods on the same eligible rows. Equal counts can hide the loss of a particular site. The primary criterion also requires the candidate to retain each site usable by either nonlinear control. A sensitivity comparison of coordinate origins uses the same intersection under both conventions.

## Allocation and statistical limits

The audited surface allocation shared no native blocks, survey assignment cubes or decoded payload hashes with either training or development. Training and development shared only the digest of an all-zero block. Adjacent blocks can touch in both frames. The separation establishes nonreuse without a spatial buffer, and nearby measurements may remain correlated.

`paired_stats.summarize` forms paired differences at the same vertices and gives each of the three mesh means equal weight. The primary bootstrap takes 10,000 draws with seed 84127. It samples occupied 256-voxel survey cubes with replacement and applies the same multiplicity to every vertex in a selected cube across meshes and methods. It repeats the calculation with 512-voxel cubes. An equal-cube sensitivity averages observations within each occupied cube and weights cubes equally.

The simultaneous intervals use the 95th percentile of the largest absolute departure of either primary contrast from its observed paired mean in each draw. Ordinary intervals use the 2.5th and 97.5th percentiles. Draws missing a mesh are counted and dropped jointly. Intervals are suppressed with fewer than five occupied cubes, fewer than two cubes in any mesh, more than 5% of draws missing a mesh or fewer than 1,000 usable draws. These descriptive intervals concern one specimen and acquisition pair. Individual vertices and interpolation taps are not independent replications.
