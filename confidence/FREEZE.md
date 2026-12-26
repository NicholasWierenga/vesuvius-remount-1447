# Optional coordinate support check · analysis freeze

26 December 2026 UTC. This is an exploratory follow-up. Evaluation and reserve outcomes were already seen during preparation of the benchmark figures. For this exercise only training and development measurements were used to build and compare scores. This note fixes the rule and utility criteria before joining any new support scores to evaluation or reserve outcomes. There is no independent replication claim. No change to ScrollPhase is permitted.

## Inputs and selection

The two stages use 4,429 accepted B → C and 953 accepted A → B training pairs. Hold out one of five balanced random folds at a time within each stage using NumPy default_rng(1447) on the repeating fold IDs. Refit the original weighted continuous fields, including the A phase terms, using the other four folds. Measure omitted-landmark Euclidean misses before sampling the cubic lattice, in that stage's output voxels. No CT samples, meshes, target matches at query points, model updates or public-map residuals enter the point score.

Calculate support at each source block center, XYZ = 64 × block + 31.5. This applies equally to failed and successful references. The measured endpoint is the existing local FFT discrepancy at the sub-block overlap point, which need not be the center. Report the sensitivity to scoring at the exact accepted source points as a secondary check.

For each stage take the 24 nearest training anchors using native XYZ, doubling the Z coordinate for B → C to match the fitting geometry. Let D be distance to the 24th neighbor divided by the median 24th-neighbor distance among training anchors, excluding self. Let M be the median omitted-anchor miss in that neighborhood. The ranking score is M × sqrt(D). For an A input calculate this once at A and once at its frozen prediction in B. Combine the two stage scores in quadrature after multiplying the A → B component by 8.640 / 8.139. This is an ordering heuristic. It does not assume that the two physical errors are independent.

Seven descriptors are listed in development_screen.csv. The selected one, combined50, has the best minimum Spearman rank correlation across the two source types on accepted development sites (B 0.583, A 0.377). Compare the selected score against compactness alone (D), M alone, normalized nearest distance and a height/radius score. For these last two use the worse normalized distance across stages. The geometric score is the maximum of radial fraction from the detector axis (4171,4171) relative to the largest training radius and absolute distance from the training Z midrange divided by half the training Z range.

## Locked decisions

Each descriptor marks the development upper quartile for review using all 192 source sites of each type, regardless of acceptance. The combined50 thresholds are 0.25248590087507483 for B and 0.3772438136507742 for A, inclusive. Out-of-range destinations or stages outside the paired crop guard (XY 256–7999, B Z 1750–22700, A Z 1800–22783), beyond maximum training radius, or above any development maximum of nearest, D or combined50 receive a separate outside status. At such points withhold quantitative examples. This guard is shared by all comparators. The screening implementation is in support.py.

Use evaluation and reserve separately, and B and A separately. Retain all attempts. Count FFT and grid failures in each stratum with causes. For scoreable sites report median, P90, maximum, fractions above 0.5 and 1 C voxel, and how often each group's development P90 actually covers its observations. Include the worst unflagged cases. Report Spearman association on all accepted sites and uncertainty from 2,000 resamples of the 24 whole bands with replacement using seed 1447. Also report a paired bootstrap interval for the P90 difference between review and ordinary. The secondary grid endpoint is raw candidate Pearson r on the independently eligible shared grid. Its median is descriptive.

For either source to warrant an experimental review cue, require both splits to have Spearman ≥ 0.20, at least 20 accepted sites in each of ordinary and review, a review group P90 at least 1.20 × ordinary P90 and a greater fraction above 0.5, and a total review plus outside burden of 10–45% of attempted sites. Failure means geometry-only output for that source. To display numerical development reference ranges, additionally require observed coverage of each group's development P90 between 80% and 97.5% inclusive, and the observed rate above 0.5 within 10 percentage points of development in every group of both splits. Otherwise withhold ranges. These are practical screening criteria for this exploratory analysis. No individual point is certified accurate.

## Frozen files

SHA-256 with LF line endings.

| File | SHA-256 |
|---|---|
| support.py | 58720a3b624619fdb9c8a8461d03bc88f9af3bb57f5cf8e4a0590c1419f98da6 |
| calibrate.py | 635a8339d5673520b0b0ab0ba53b4cf503cc4ffba59013f25c82f390b3e7e781 |
| anchors.csv | 04adcf4abfed99f498caf12017b0802fc9ab07870aeb11bcc00537c9d34e45f3 |
| development.csv | 77c095275fb0bc622b7d4b6334368844911b7a5bf591287eeeb97b50efd4e984 |
| development_screen.csv | 322e699b86746b87318bca6f40c9d5d7da2db03986b96a3e22799bc0d547c127 |
