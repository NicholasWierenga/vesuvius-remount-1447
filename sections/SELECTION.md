# Section selection

These are post-evaluation illustrations. The following rule was set before inspecting any CT sections for this demonstration. The site scores were already known. No model or registration parameter will change.

1. Use B → C on evaluation only. Start with the 319 accepted FFT matches. For each, subtract the ScrollPhase distance from the affine-then-averaged baseline distance.
2. Make three lists. Use all accepted matches for the typical change, reductions strictly above one C voxel for the large change, and negative reductions for the reversal. Within each list rank by absolute distance from its median change, then by increasing zero-based site ID.
3. Starting at each list's first site, require all 729 locations of the frozen common grid, a complete 25 × 25 central section in all three orientations, and nonzero source and interpolation support for both maps on those sections. Require source points within the same empirical calibration guard as the paired crop command. Use the first eligible site in each list. No image appearance, sectional correlations or intensity levels enter the ranking.
4. Center all three sections on the original grid midpoint, computed solely from the two published remount predictions and affine geometry. Display XY at native B sampling in the main figure. Show the central XZ and YZ sections as complementary views. Use one intensity scale and one overlay definition for all sites. Never shift, rotate or tune a section to improve its appearance.

## Implementation note after the first proof

The published table values are parsed as exact decimal numbers for ranking. The 12 reductions above one voxel have two equally central observations. Binary floating point in the initial proof made site 915 appear closer to that median by about 2 × 10⁻¹⁶ voxel. Applying the specified ID tiebreak puts site 635 first. The final two comparison figures use 635. A supplemental close-up retains 915, the other central case, so both are visible. Site 843 ranked first among the reversals but had only 324 shared grid samples. Site 991 had all 729 and passed the remaining checks.
