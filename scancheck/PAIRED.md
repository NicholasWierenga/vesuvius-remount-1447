# Paired statistics for the original PHerc1447 scan

The [fixed plan](PAIRED_PLAN.md) and [scorer](paired_stats.py) concern A (the original 116 keV reconstruction) to C (the separate 99 keV acquisition). This page records the already public controls. Their original grid support predates the seven-route test and can differ from the later common intersection. No result for the challenger can be inferred from this table.

## Public controls

Distances are median Euclidean discrepancies to accepted automated FFT matches in 8.139 µm C voxels. Correlations are medians of Pearson correlations on the original four-route common grid, with one vote per usable site. The average route means the coordinate-wise mean of the two public prior maps.

| Method | Evaluation distance | Reserve distance | Evaluation correlation | Reserve correlation |
|---|---:|---:|---:|---:|
| Remount | 0.36096 | 0.34423 | 0.91901 | 0.92446 |
| ckchmod | 0.84533 | 0.87340 | 0.89329 | 0.89239 |
| scroll-relink | 0.82803 | 0.89244 | 0.89330 | 0.88960 |
| Coordinate mean | 0.76764 | 0.85316 | 0.90068 | 0.89493 |

The [public totals](public_control_totals.json) cover all 528 attempts. There were 332 accepted FFT matches on 336 evaluation attempts and 186 on 192 reserve attempts. In each split, misses include ambiguous or weak matches, boundary peaks and local disagreement. All original raw grids were usable, including ten sites without accepted FFT matches. Source samples numbered 244,778 and 139,819.

## Offline reproduction

Use Python 3.10 or later with NumPy. Provide the reviewed height_stats.py from the direct-refit audit and the pinned [public Remount checkout](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5). Paths below are illustrative and output files must be new.

~~~sh
python -B paired_stats.py --a5 ../remount --controls-only --height-stats ../refit/height_stats.py --output ../private/public_check.json
python -B paired_stats.py --a5 ../remount --comparison ../private/comparison.csv --height-stats ../refit/height_stats.py --output ../private/paired.json
~~~

The four-control command reads only the pinned public references. The second command requires the complete, separately computed comparison CSV described in the plan. Source files and the shared height estimator are checked by SHA-256 after line-ending normalization. The scorer rejects duplicate or missing IDs, public reference changes, mixed success inside a score vector or increasing common support. The public four-route control reproduction tolerance is 10⁻⁷.

The optional --masks argument accepts a local NPZ of named Boolean arrays. Each must contain 528 entries in evaluation then reserve order, increasing global site index within each split. True includes an attempt in that named sensitivity analysis. The main roster stays unchanged. Missing coverage in an original band suppresses both interval estimates, with counts retained. An empty subset has no method or contrast scores.

For Python integration, call load_rows(a5, comparison) followed by summarize(rows, masks, height_stats=path). The returned splits object is keyed by eval and reserve. Each endpoint gives counts, statuses, per-route summaries and comparisons keyed by the route compared against scrollread. Positive paired differences favor the named route. ci24 and ci12 are the marginal 95% percentile bounds for the median paired difference under resampled height bands and adjacent band pairs. Read sensitivity[name] separately from the complete split summaries. No pooled cross-split result is computed.

Set the HEIGHT_STATS environment variable to the reviewed estimator path before running python -B test_paired_stats.py, or place that file alongside this script. The offline tests use synthetic inputs and the frozen public totals. Credit to the Vesuvius Challenge, Remount, ckchmod and scroll-relink. See the project data and code notices for source revisions and terms. This analysis was prepared by an AI coding agent without independent human review.
