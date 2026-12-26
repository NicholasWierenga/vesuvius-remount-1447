# PHerc. 841 · positive-tap local confirmation

26 December 2026 UTC. Added before evaluation and reserve CT access, after the development-only support diagnostic. The [whole-block rule](SENSITIVITY.md) retained only one of 21 accepted development matches, in part because textured survey blocks frequently have a small number of isolated zero-valued intensities. The whole-block result stays in the report.

For each accepted FFT reference independently, center a 9³ D0 grid at the nearest integer source midpoint using ties to even. Sample every three voxels from −12 to +12 per axis. Using only the matched pair and the original orientation linear part, map this grid to F2 by `target_mid + L @ (point − source_mid)`. Also compare against the same F2 locations displaced by exactly ±1 F2 voxel along each of the three axes. These six alternatives serve as local controls.

Require complete in-bounds support for all 729 D0 samples and every positive-weight F2 trilinear corner at all seven shifts. Require strictly positive observed samples and standard deviation ≥3 separately for the source and for each of the seven sampled signals. Compute raw Pearson r at all seven shifts without filtering, remapping or removal of individual voxels. Require r ≥0.60 at the measured correspondence and no larger r at any of the six displaced locations. Retain every reason for exclusion. Never replace or move a measured match.

Report a separate matched subset passing the confirmation and complete all-map intensity grid. This is a local consistency check using the same CT blocks. It cannot make the original FFT analysis independent of its mask neighborhood or disambiguate repeated parallel layers. The primary analysis and the earlier strict sensitivities do not change.

For the supplemental atlas comparison, also report a geometry-only subset beyond 160 D0 or F2 voxels in maximum-coordinate distance in **both** frames from the atlas's own listed landmarks and holdout centers. The original draw predated the inclusion of this alternative, so the full sample remains primary.
