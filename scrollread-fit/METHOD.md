# PHerc.1447 registration with ScrollRead

**Comparator.** Use the MIT implementation by the ScrollRead contributors, `phantom755/scrollread` revision `f167a1db886796084370361e2ea4011c3ff731ba`. The named `second` fit maps **A0 20250521151220 → C0 20261223111419** directly. Both base grids are level zero. Their pitches are 8.640 and 8.139 µm respectively. Initialize scale with the full quotient 8.640 / 8.139. The `sharper` reconstruction plays no role.

## Fit

The pinned command is `scrollread fit PHerc1447 second second.npz`. The offline wrapper calls its upstream `move.fit` entry point with the same named packed sources mirrored locally. Keep the map in source-to-destination ZYX voxel-center order. Report any XYZ conversion or numerical inverse separately.

1. Compare the complete level-5 volumes. Use the upstream intensity cutoff of 30, end exclusions, Gaussian smoothing and CPU PyTorch permutation with seed 0. Sample up to 60,000 source points. Search azimuth in 6° steps, then run 600 Adam updates of rotation, translation and per-axis scale.
2. Refine at levels 4 and 3, using the original level-5 occupancy mask to place nodes 500 and 400 **base voxels** apart respectively. Run two turns per level on 32³ cubes in batches of 48. Keep the upstream spectral peak and neighbor checks. The displacement lattice spacing remains 256 source voxels.
3. Fewer than four clear nodes in either turn terminates the fit. Promotion uses the last turn's fraction with peak ratio **above 1.6**, before neighbor filtering, among all attempted nodes. Below 70% at level 4 the fit fails. Below 70% at level 3 it retains level 4. Record an empty retained field as an affine-only outcome.

## Reproduction and comparison

The source preflight is dated 2026-12-26 01:53:38 UTC. Use CPU PyTorch 2.16.0, NumPy 2.5.5, SciPy 1.18.1 and vc-delta3d 0.3.2. Record runtime versions, hardware and UTC start and finish. One numerical thread and a three-core cap coexist with upstream pools of 48 local cube readers and eight patch workers. Mirroring separately permits three concurrent network jobs. Record transfer bytes and retries separately from local cube requests, cache misses and instrumented fit time. A fixed seed does not guarantee identical floating-point decisions across builds.

Log failures and the attempted, clear and retained node counts for each returned level. Lock the final level and map digest and verify reload before external scoring. Compare shared eligible voxels and count exclusions. Peak qualification measures image agreement. Estimate uncertainty by spatial region. Disclose image overlap with the full-volume fit. Withholding reference locations and outcomes alone cannot establish an independent image holdout.
