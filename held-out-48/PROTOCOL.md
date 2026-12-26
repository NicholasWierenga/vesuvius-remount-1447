# External check on 48 local CT correspondences

Fixed 26 December 2026, 00:34 UTC before running any transfer or overlap calculation on these rows. This is a retrospective external comparison. The published ckchmod summary and CSV format were known, as were earlier ScrollPhase experiments on this scroll. No claim of prospectively withheld observations for every method.

## Data and direction

Use all 48 rows of [ckchmod’s test.csv](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/results/test.csv), SHA-256 `6aecfd5b21201ca65e745d5280f5dfb1ce35234593e4e589563d0737ace499fc`. Accept no replacement data, coordinate search, refit, alignment update or tuning. Record every unavailable row or failed prediction. A missing or corrupted file invalidates the run. Keep the full usable set primary even if the overlap checks below flag rows.

[Upstream evaluation.py](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/evaluation.py) adds the measured translation to the preliminary target point and reverses internal ZYX into XYZ for both CSV coordinate triples. Use the published four-decimal `old_x,y,z` as level-zero source A (20250521151220) and `new_x,y,z` as target C (20261223111419). No further offset. Distances are Euclidean norms in native C voxels, 8.139 µm per voxel. Before evaluating ScrollPhase, reproduce ckchmod’s reported affine and spline per-row errors to within 0.00025 voxel, allowing for CSV rounding. Verify published median, 90th percentile and worst distance to rounding. Stop if the reproduction check fails.

## Comparisons

Use the supplied frozen ScrollPhase calibration SHA-256 `a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1`. A → C is `load_model("PHerc1447").old_to_new`. Compare on the same sites with all four alternatives.

1. ckchmod’s forward A → C affine plus spline.
2. scroll-relink’s inverse A → C affine plus full inverse spline.
3. Equal arithmetic mean of the preceding two predictions in C coordinates.
4. HARMOS v2 default point mode A → B (VCTomo 20261223155235), followed by `load_model("PHerc1447-sharp").old_to_new` from B → C. This shares a field with the candidate.

Report median and 90th percentile error as the main endpoints. Also report mean, RMS, maximum, counts over 1, 2 and 5 voxels, paired wins/losses/ties, and the median of paired site differences. Smaller error wins. Every difference is ScrollPhase minus comparator. Report exact wins and directionally ambiguous differences within ±0.0005 voxel as an additional rounding check. Always include every comparator and sensitivity result.

Use 20,000 paired resamples of whole depth strata, NumPy default_rng seed 144748, to give descriptive 95% percentile ranges for differences of medians and 90th percentiles. The [upstream design](https://github.com/ckchmod/pherc1447-rescan/blob/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/design.py) writes four consecutive test rows per stratum. Preserve rows within each resampled stratum, including all repetitions, using occupied strata in each subset. Also report ranges on deleting one stratum. Use NumPy linear quantiles. Suppress intervals if fewer than four strata survive. No p-values, fitted weights, multiple-comparison or new-scroll inference.

## Spatial reuse checks

Test cells are 64³ at level one, covering 128³ native voxel centers, with cell keys in level/Z/Y/X order. Compare their full support to *every planned* 64³ level-zero training block in `sites.json` and `extra.json`, including rejected matches. Match A and C in their own frames. To check possible reuse from B, transform the eight corners of the A support box by the published scroll-relink A → B inverse affine and bound them by an axis-aligned box. This is a proxy for physical overlap, so require an extra margin. Measure the minimum Chebyshev gap between voxel support boxes in each frame. The following nested checks are fixed in advance.

- **Disjoint** requires no shared native A or C voxel support in the calibration manifest.
- **Buffered** requires at least 64 native voxels of clear space in A, C and the B proxy from every calibration block, including dense B/C blocks.
- **Strict** applies the same 64-voxel buffer to every planned block including development, evaluation and reserve. Also exclude A or C test-cell centers within 352 native voxels in Chebyshev distance of either public spline’s training landmarks in that frame, matching ScrollPhase’s prior-screen radius.

List excluded site IDs and counts by rule. The screens do not guarantee independence of the underlying material, reconstructions, other projects’ processing, model choices or training data. Both projects used whole-scroll previews. ScrollPhase used the two published maps to initialize parts of calibration. The 48 matches come from a different automated procedure with unknown physical error. The check can quantify agreement with external local references only.
