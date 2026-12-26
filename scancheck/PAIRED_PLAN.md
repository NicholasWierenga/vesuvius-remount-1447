# Fixed paired comparison on PHerc1447 A to C

Frozen 26 December 2026 UTC before receiving or inspecting challenger scores. The published Remount results and earlier B-to-C refit audit were known. This additional comparison is retrospective. It does not turn the original evaluation or reserve samples into previously unseen data. No fitting, tuning, threshold selection or replacement of failed sites is permitted in this analysis.

## Population and routes

Use only source old (A, 20250521151220) to the remount (C, 20261223111419). The [public roster and original study](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5) fix site identities, bands, splits, automated match acceptance, and original source grid definitions. sites.json SHA-256 after LF normalization is ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b. Keep 336 evaluation attempts and 192 reserve attempts, 14 and eight in each of 24 bands. Never merge splits.

The primary contrast is Remount A to C (scrollphase) against scrollread A to C. Report three supplementary comparisons against the same challenger in the same order of subtraction. These use HARMOS followed by Remount (harmos_remount), HARMOS followed by the direct scroll-relink refit (harmos_refit), and the public ckchmod and scroll-relink coordinate mean (average). Also report the individual public ck and relink metrics. All seven routes stay fixed. The coordinate mean averages predicted locations before evaluation. No per-location selection.

## Endpoints

At each accepted FFT correspondence, use Euclidean discrepancy in C voxels, 8.139 micrometers each. Smaller is favorable. The signed effect for a specified route is scrollread distance minus that route's distance. The primary numerical summary is the median of these site differences. Report per-route medians, 90th percentiles, maxima, and counts strictly above one and two voxels. For each paired comparison include transitions in both directions across both cutoffs, wins, ties, losses and worst signed change.

Separately include every eligible raw CT correlation, including sites with no accepted FFT match. All seven routes must share the same source and destination support within each grid. Require at least 100 shared samples and the frozen variation criterion. Report earlier, six-route, and seven-route support and status totals. Compute no correlation for a failed grid. Report each route's median, 10th percentile, minimum and mean. Here the signed effect is route correlation minus scrollread correlation. Higher is favorable. Treat each usable grid as one observation. A positive effect favors the named route for either endpoint. No global win is inferred from one favorable summary.

Keep both failure rosters and the original attempt counts. Rows are matched by unique global site index with exact split and height-band agreement. Partial score vectors, moved rows or silent exclusions invalidate the replay. If a split does not cover all bands for an endpoint, report the available data and omit the full-height intervals for that endpoint.

## Spatial variation

Within each split, sample 24 complete height bands with replacement in each of 10,000 NumPy default_rng draws, seed 1447. Preserve every eligible site within each sampled band and use the same sampled bands across all methods. A repeated band repeats every site it contains. The central 95% percentile limits summarize the distribution of pooled site medians of paired differences. This preserves the observed unequal eligible counts. Also report per-band directions, the median of band medians and the range after omitting each band once.

For spatial sensitivity, combine consecutive bands starting with 0 and 1 into 12 fixed pairs. Repeat the same calculation with 12 groups and the same seed. The second grid and leave-one-out analyses are sensitivity checks. The intervals are marginal and unadjusted for multiple comparisons. Local spatial correlation, shared priors, any overlap with calibration or previews, and the single specimen limit generalization. The two endpoints and the two sets are related. A measured agreement with automated matches is not physical ground truth or an ink-reading result.

The scoring input is comparison.csv, one row per attempt, with split, site_index, band, fft_status, grid_status, n_source, old_shared, shared, old_grid_status, six_shared, six_grid_status, and named columns fft_METHOD and grid_METHOD. Earlier supported correlations are old_grid_METHOD for the original four and six_grid_METHOD for the six controls. Only aggregate results enter the packet.
